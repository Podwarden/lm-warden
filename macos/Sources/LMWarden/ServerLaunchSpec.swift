// ServerLaunchSpec — pure argv/env builder for the embedded server child
// process (Metal design §3 and §4; the Rust front door, Task 8).
//
// The ServerSupervisor spawns one child: `lmw` (Contents/Resources/bin/lmw),
// the front door. lmw runs the migrations (LMW_SQL_DIR), starts the bundled
// interpreter as `LMW_PYTHON_CMD` = `python -I -B -m uvicorn app.main:app`
// (appending `--host 127.0.0.1 --port <free port>` itself), waits for its
// /healthz and then listens on VW_LISTEN = `<host>:<port>`, serving /ui from
// VW_WEBUI_DIR and forwarding the rest. lmw takes no arguments: everything is
// in the environment. This type owns only the argv and environment it hands to
// that child — it does not spawn, wait, or kill.
//
// The design pins three things here: bind 127.0.0.1 unless LAN sharing asks
// for 0.0.0.0 (the app's `bind_host`/`bind_port` config is dead), run the
// interpreter with `-I` (isolated; never `pip install` at runtime) and `-B`
// (never write a .pyc into the signed bundle -- PYTHONDONTWRITEBYTECODE would
// be ignored under -I), and inject VW_DATA_DIR,
// VW_HF_CACHE_DIR, VW_COOKIE_SECRET (from Keychain), VW_SHELL_TOKEN (minted
// per-launch; stripped when absent), VW_PARENT_PID (the belt against a
// headless child outliving the parent; lmw passes it on to the Python app,
// whose watcher also fires when lmw itself dies) and VW_WEBUI_DIR (the bundled
// web UI export lmw serves at /ui; stripped when absent) and
// VW_MODULES_BUNDLED_DIR (the bundled engine manifests; stripped when absent).
import Foundation

/// Failure to build a `ServerLaunchSpec` from the given launch inputs.
enum LaunchSpecError: Error, Equatable {
    case emptyPythonPath
    case relativeLMWPath(String)
    case invalidPort(Int)
    case relativeDataDir(String)
    case relativeSQLDir(String)
    case badCookieSecret
    /// The token never rides along with the error, so it can never be logged.
    case badShellToken
    case relativeWebUIDir(String)
    case relativeModulesDir(String)
}

/// Pure argv/environment for the embedded server child (`lmw`).
///
/// Built by `ServerLaunchSpec.make`. The server supervisor reads `executable`
/// and `arguments` for the `Process` and merges `environment` over the child
/// process's environment.
struct ServerLaunchSpec: Equatable {
    let executable: URL
    let arguments: [String]
    let environment: [String: String]

    // planner-22 DEFAULT_BACKEND decision: the Swift launcher sets
    // LMW_PLATFORM_PROFILE=apple so the app's platform profile is "apple".
    static let platformProfile = "apple"

    /// The variable lmw reads to serve the UI export at /ui.
    static let webuiEnvironmentKey = "VW_WEBUI_DIR"

    /// The variable lmw reads for the engine manifests shipped inside the app.
    static let modulesEnvironmentKey = "VW_MODULES_BUNDLED_DIR"

    /// The interpreter flags and module lmw runs the app with; lmw appends
    /// `--host 127.0.0.1 --port <p> --no-proxy-headers`.
    static let pythonArguments = ["-I", "-B", "-m", "uvicorn", "app.main:app"]

    /// lmw settings the shell owns by leaving them unset: an inherited value
    /// must not pin the child's port or put a limit on its start-up (the
    /// supervisor's own health polling has none).
    static let strippedLMWKeys = ["LMW_CHILD_PORT", "LMW_CHILD_READY_TIMEOUT_S"]

    /// Build a launch spec, validating inputs in a fixed order (the first
    /// failure wins): empty `pythonPath` → `emptyPythonPath`; `lmwPath` not
    /// absolute → `relativeLMWPath`; `port` outside 1...65535 →
    /// `invalidPort`; `dataDir` not absolute → `relativeDataDir`; `sqlDir`
    /// not absolute → `relativeSQLDir`; `cookieSecret` shorter than 32
    /// characters or containing whitespace → `badCookieSecret`; a non-nil `shellToken` failing `ShellToken.isValid`
    /// → `badShellToken`; a non-nil `webuiDir` that is not absolute →
    /// `relativeWebUIDir`; a non-nil `modulesDir` that is not absolute →
    /// `relativeModulesDir`.
    ///
    /// `webuiDir` is the static UI export (bundle-webui.sh lays it at
    /// Contents/Resources/webui); lmw serves it at /ui when VW_WEBUI_DIR
    /// names it. nil leaves the variable out, so there is no /ui.
    ///
    /// `modulesDir` is the bundled engine manifests (bundle-modules.sh lays them at
    /// Contents/Resources/modules); lmw reads them through VW_MODULES_BUNDLED_DIR.
    /// nil leaves the variable out, and an inherited one is stripped.
    ///
    /// `lmwPath` is the front door the child runs (bundle-lmw.sh lays it at
    /// Contents/Resources/bin/lmw); `sqlDir` is the migrations directory lmw
    /// applies before it starts `pythonPath`; `port` and `host` are where lmw
    /// listens.
    static func make(
        pythonPath: String,
        lmwPath: String,
        sqlDir: String,
        port: Int,
        dataDir: String,
        parentPID: Int32,
        cookieSecret: String,
        host: String = "127.0.0.1",
        hfCacheDir: String? = nil,
        baseEnvironment: [String: String] = [:],
        shellToken: String? = nil,
        webuiDir: String? = nil,
        modulesDir: String? = nil,
        buildVersion: String? = nil
    ) throws -> ServerLaunchSpec {
        if pythonPath.isEmpty {
            throw LaunchSpecError.emptyPythonPath
        }
        guard lmwPath.hasPrefix("/") else {
            throw LaunchSpecError.relativeLMWPath(lmwPath)
        }
        guard (1...65535).contains(port) else {
            throw LaunchSpecError.invalidPort(port)
        }
        guard dataDir.hasPrefix("/") else {
            throw LaunchSpecError.relativeDataDir(dataDir)
        }
        guard sqlDir.hasPrefix("/") else {
            throw LaunchSpecError.relativeSQLDir(sqlDir)
        }
        guard cookieSecret.count >= 32, !cookieSecret.contains(where: { $0.isWhitespace }) else {
            throw LaunchSpecError.badCookieSecret
        }
        if let shellToken, !ShellToken.isValid(shellToken) {
            throw LaunchSpecError.badShellToken
        }
        if let webuiDir, !webuiDir.hasPrefix("/") {
            throw LaunchSpecError.relativeWebUIDir(webuiDir)
        }
        if let modulesDir, !modulesDir.hasPrefix("/") {
            throw LaunchSpecError.relativeModulesDir(modulesDir)
        }

        var environment = baseEnvironment
        environment["LMW_PLATFORM_PROFILE"] = ServerLaunchSpec.platformProfile
        environment["VW_DATA_DIR"] = dataDir
        environment["VW_PARENT_PID"] = String(parentPID)
        environment["VW_COOKIE_SECRET"] = cookieSecret
        environment["PYTHONUNBUFFERED"] = "1"
        environment["VW_LISTEN"] = "\(host):\(port)"
        environment["LMW_SQL_DIR"] = sqlDir
        environment["LMW_PYTHON_CMD"] = ([shellQuoted(pythonPath)] + pythonArguments).joined(separator: " ")
        for key in strippedLMWKeys {
            environment.removeValue(forKey: key)
        }
        // The app's release, for the backend's daily update check
        // (app/updates); a value the caller's environment already pins wins.
        if let buildVersion, !buildVersion.isEmpty, environment["VW_BUILD_VERSION"] == nil {
            environment["VW_BUILD_VERSION"] = buildVersion
        }
        if let hfCacheDir {
            environment["VW_HF_CACHE_DIR"] = hfCacheDir
        }
        if let shellToken {
            environment[ShellToken.environmentKey] = shellToken
        } else {
            // nil means "no shell": an inherited VW_SHELL_TOKEN (e.g. the
            // app's own shell env) must not reach the child.
            environment.removeValue(forKey: ShellToken.environmentKey)
        }
        if let webuiDir {
            environment[ServerLaunchSpec.webuiEnvironmentKey] = webuiDir
        } else {
            // nil means "no bundled UI": an inherited VW_WEBUI_DIR must not
            // make lmw serve a directory the app did not choose.
            environment.removeValue(forKey: ServerLaunchSpec.webuiEnvironmentKey)
        }
        if let modulesDir {
            environment[ServerLaunchSpec.modulesEnvironmentKey] = modulesDir
        } else {
            // nil means "no bundled modules": an inherited value must not make lmw
            // trust a directory the app did not choose.
            environment.removeValue(forKey: ServerLaunchSpec.modulesEnvironmentKey)
        }
        // Isolated interpreter (§3): PYTHONPATH/PYTHONHOME would reach into a
        // foreign site-packages, defeating the -I isolation.
        environment.removeValue(forKey: "PYTHONPATH")
        environment.removeValue(forKey: "PYTHONHOME")

        return ServerLaunchSpec(
            executable: URL(fileURLWithPath: lmwPath),
            arguments: [],
            environment: environment
        )
    }

    /// `word` as one POSIX shell word, for lmw's shell-split LMW_PYTHON_CMD:
    /// as-is when it holds only characters no shell treats specially, else in
    /// single quotes with each embedded `'` written `'\''`. The bundled
    /// interpreter's path has spaces ("LM Warden.app/.../LM Warden Server").
    static func shellQuoted(_ word: String) -> String {
        let plain = CharacterSet(charactersIn:
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/._-+:@%,=")
        if !word.isEmpty, word.unicodeScalars.allSatisfy({ plain.contains($0) }) {
            return word
        }
        return "'" + word.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// A human-readable description that never exposes the cookie secret or
    /// the shell token: the executable path, the space-joined arguments, and
    /// the environment keys sorted ascending as `KEY=value` lines with
    /// VW_COOKIE_SECRET's and VW_SHELL_TOKEN's values printed as `<redacted>`.
    var redactedDescription: String {
        var lines = [executable.path, arguments.joined(separator: " ")]
        let redacted = redactedEnvironment
        for key in redacted.keys.sorted() {
            lines.append("\(key)=\(redacted[key] ?? "")")
        }
        return lines.joined(separator: "\n")
    }

    /// `environment` with VW_COOKIE_SECRET's and VW_SHELL_TOKEN's values
    /// replaced by `<redacted>` (exact, case-sensitive keys, as the backend
    /// reads them).
    private var redactedEnvironment: [String: String] {
        var redacted = environment
        for key in ["VW_COOKIE_SECRET", ShellToken.environmentKey] where redacted[key] != nil {
            redacted[key] = "<redacted>"
        }
        return redacted
    }
}

// The cookie secret and the shell token are secrets: a spec printed,
// interpolated or dumped (String(describing:), String(reflecting:), dump, an
// XCTest failure message such as XCTAssertEqual on two specs) shows them
// redacted, never the values.
extension ServerLaunchSpec: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    var description: String { redactedDescription }

    var debugDescription: String { redactedDescription }

    var customMirror: Mirror {
        Mirror(self, children: [
            "executable": executable,
            "arguments": arguments,
            "environment": redactedEnvironment,
        ])
    }
}
