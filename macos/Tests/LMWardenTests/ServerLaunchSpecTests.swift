import XCTest
@testable import LMWarden

final class ServerLaunchSpecTests: XCTestCase {
    /// A valid 32-character secret with no whitespace.
    private var validSecret: String { String(repeating: "a", count: 32) }

    /// A valid 64-hex shell token, mirroring `ShellToken.generate`'s output.
    private var validShellToken: String { String(repeating: "ab", count: 32) }

    private func spec(
        pythonPath: String = "/opt/python/bin/python3",
        lmwPath: String = "/opt/lmw/bin/lmw",
        sqlDir: String = "/opt/app/db/sql",
        port: Int = 8000,
        host: String = "127.0.0.1",
        base: [String: String] = [:]
    ) throws -> ServerLaunchSpec {
        try ServerLaunchSpec.make(
            pythonPath: pythonPath,
            lmwPath: lmwPath,
            sqlDir: sqlDir,
            port: port,
            dataDir: "/data",
            parentPID: 4242,
            cookieSecret: validSecret,
            host: host,
            baseEnvironment: base
        )
    }

    /// The shell starts `lmw` (Task 8), which starts the server itself: lmw
    /// takes everything from its environment, so the argv carries nothing.
    func testArgumentsEmpty() throws {
        XCTAssertEqual(try spec().arguments, [])
        XCTAssertEqual(try spec(port: 9123, host: "0.0.0.0").arguments, [])
    }

    /// lmw listens on VW_LISTEN = `<host>:<port>`: loopback by default, every
    /// interface when the caller passes 0.0.0.0 (LAN sharing).
    func testListenAddress() throws {
        XCTAssertEqual(try spec().environment["VW_LISTEN"], "127.0.0.1:8000")
        XCTAssertEqual(try spec(port: 9123, host: "0.0.0.0").environment["VW_LISTEN"], "0.0.0.0:9123")
    }

    /// LMW_PYTHON_CMD is the interpreter with `-I -B -m uvicorn app.main:app`
    /// (lmw appends `--host 127.0.0.1 --port <p>`). `-B` is on the argv, not
    /// PYTHONDONTWRITEBYTECODE: `-I` ignores every PYTHON* variable.
    func testPythonCommand() throws {
        XCTAssertEqual(
            try spec().environment["LMW_PYTHON_CMD"],
            "/opt/python/bin/python3 -I -B -m uvicorn app.main:app"
        )
    }

    /// lmw shell-splits LMW_PYTHON_CMD, and the bundled interpreter's path has
    /// spaces in it ("LM Warden.app", "LM Warden Server"): the path goes in
    /// single quotes, an embedded single quote as `'\''`.
    func testPythonCommandQuotesThePath() throws {
        let bundled = ShellAppDelegate.bundledPythonPath(bundlePath: "/Applications/LM Warden.app")
        XCTAssertEqual(
            try spec(pythonPath: bundled).environment["LMW_PYTHON_CMD"],
            "'/Applications/LM Warden.app/Contents/Resources/python/bin/LM Warden Server' -I -B -m uvicorn app.main:app"
        )
        XCTAssertEqual(
            try spec(pythonPath: "/tmp/it's/python").environment["LMW_PYTHON_CMD"],
            "'/tmp/it'\\''s/python' -I -B -m uvicorn app.main:app"
        )
    }

    /// LMW_SQL_DIR names the migrations lmw applies before it starts the app.
    func testSQLDir() throws {
        XCTAssertEqual(try spec().environment["LMW_SQL_DIR"], "/opt/app/db/sql")
    }

    /// The shell owns lmw's child settings: an inherited LMW_CHILD_PORT or
    /// LMW_CHILD_READY_TIMEOUT_S never reaches lmw, nor a VW_LISTEN or
    /// LMW_PYTHON_CMD other than the spec's own.
    func testInheritedLMWSettingsDoNotLeak() throws {
        let env = try spec(base: [
            "LMW_CHILD_PORT": "9999",
            "LMW_CHILD_READY_TIMEOUT_S": "1",
            "VW_LISTEN": "0.0.0.0:1",
            "LMW_PYTHON_CMD": "evil",
            "LMW_SQL_DIR": "/elsewhere",
        ]).environment
        XCTAssertNil(env["LMW_CHILD_PORT"])
        XCTAssertNil(env["LMW_CHILD_READY_TIMEOUT_S"])
        XCTAssertEqual(env["VW_LISTEN"], "127.0.0.1:8000")
        XCTAssertEqual(env["LMW_PYTHON_CMD"], "/opt/python/bin/python3 -I -B -m uvicorn app.main:app")
        XCTAssertEqual(env["LMW_SQL_DIR"], "/opt/app/db/sql")
    }

    /// The shell launches the renamed interpreter bundle-python.sh lays down:
    /// `<bundle>/Contents/Resources/python/bin/LM Warden Server` (Metal
    /// design §3), so the process shows under the product's name, never
    /// "python3". It carries the product name, "LM Warden", and fits the
    /// kernel's 16-byte MAXCOMLEN process name whole.
    func testBundledPythonPathIsTheRenamedInterpreter() {
        XCTAssertEqual(ShellAppDelegate.bundledInterpreterName, "LM Warden Server")
        XCTAssertEqual(ShellAppDelegate.bundledInterpreterName.utf8.count, 16)
        XCTAssertEqual(
            ShellAppDelegate.bundledPythonPath(bundlePath: "/Applications/LM Warden.app"),
            "/Applications/LM Warden.app/Contents/Resources/python/bin/LM Warden Server"
        )
    }

    /// The front door bundle-lmw.sh lays down: `Contents/Resources/bin/lmw`.
    func testBundledLMWPath() throws {
        let lmw = ShellAppDelegate.bundledLMWPath(bundlePath: "/Applications/LM Warden.app")
        XCTAssertEqual(lmw, "/Applications/LM Warden.app/Contents/Resources/bin/lmw")
        XCTAssertTrue(try spec(lmwPath: lmw).executable.path.hasSuffix("/Contents/Resources/bin/lmw"))
    }

    /// The migrations are the bundled app's own: site-packages/app/db/sql
    /// under the embedded interpreter's lib/python3.X, whatever X is.
    func testBundledSQLDir() {
        let bundle = "/Applications/LM Warden.app"
        var listed: [String] = []
        let dir = ShellAppDelegate.bundledSQLDir(bundlePath: bundle) { path in
            listed.append(path)
            return ["libpython3.12.dylib", "pkgconfig", "python3.12"]
        }
        XCTAssertEqual(listed, ["/Applications/LM Warden.app/Contents/Resources/python/lib"])
        XCTAssertEqual(
            dir,
            "/Applications/LM Warden.app/Contents/Resources/python/lib/python3.12/site-packages/app/db/sql"
        )
        // Nothing to list (no bundled python): the path is still absolute, so
        // lmw's own "no such directory" names it in the server log.
        XCTAssertEqual(
            ShellAppDelegate.bundledSQLDir(bundlePath: bundle) { _ in [] },
            "/Applications/LM Warden.app/Contents/Resources/python/lib/python3/site-packages/app/db/sql"
        )
    }

    /// `executable` is the lmw path as a file URL.
    func testExecutableURL() throws {
        XCTAssertEqual(try spec().executable, URL(fileURLWithPath: "/opt/lmw/bin/lmw"))
    }

    /// lmw's path must be absolute: "" and "bin/lmw" throw `.relativeLMWPath`.
    func testRelativeLMWPathThrows() {
        for bad in ["", "bin/lmw"] {
            XCTAssertThrowsError(try spec(lmwPath: bad)) { error in
                XCTAssertEqual(error as? LaunchSpecError, .relativeLMWPath(bad))
            }
        }
    }

    /// The SQL dir must be absolute (lmw refuses a relative LMW_SQL_DIR).
    func testRelativeSQLDirThrows() {
        for bad in ["", "app/db/sql"] {
            XCTAssertThrowsError(try spec(sqlDir: bad)) { error in
                XCTAssertEqual(error as? LaunchSpecError, .relativeSQLDir(bad))
            }
        }
    }

    /// An empty `pythonPath` is rejected with `.emptyPythonPath`.
    func testEmptyPythonPathThrows() {
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .emptyPythonPath)
        }
    }

    /// `port` is valid only on 1...65535: 0 and 65536 throw `.invalidPort`,
    /// while the exact bounds 1 and 65535 succeed.
    func testPortBounds() {
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 0,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .invalidPort(0))
        }
        XCTAssertNoThrow(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 1,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret
            )
        )
        XCTAssertNoThrow(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 65535,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret
            )
        )
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 65536,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .invalidPort(65536))
        }
    }

    /// `dataDir` must be absolute: "" and "data" throw `.relativeDataDir`.
    func testRelativeDataDirThrows() {
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "",
                parentPID: 1,
                cookieSecret: validSecret
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .relativeDataDir(""))
        }
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "data",
                parentPID: 1,
                cookieSecret: validSecret
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .relativeDataDir("data"))
        }
    }

    /// `cookieSecret` must be >= 32 characters: 31 throws, 32 succeeds.
    func testCookieSecretLengthBound() {
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: String(repeating: "a", count: 31)
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .badCookieSecret)
        }
        XCTAssertNoThrow(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: String(repeating: "a", count: 32)
            )
        )
    }

    /// A `cookieSecret` containing any whitespace or newline is rejected.
    func testCookieSecretWhitespaceThrows() {
        let spaced = String(repeating: "a", count: 15) + " " + String(repeating: "a", count: 16)
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: spaced
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .badCookieSecret)
        }
        let newline = String(repeating: "a", count: 31) + "\n"
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: newline
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .badCookieSecret)
        }
    }

    /// Validation is ordered: an empty python path AND a bad port report
    /// `.emptyPythonPath` (first failure wins).
    func testValidationOrder() {
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 70000,
                dataDir: "relative",
                parentPID: 1,
                cookieSecret: "short"
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .emptyPythonPath)
        }
        // Bad port AND relative dataDir AND bad secret -> invalidPort.
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 70000,
                dataDir: "relative",
                parentPID: 1,
                cookieSecret: "short"
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .invalidPort(70000))
        }
        // Relative dataDir AND bad secret -> relativeDataDir.
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "relative",
                parentPID: 1,
                cookieSecret: "short"
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .relativeDataDir("relative"))
        }
        // A relative lmw path comes right after the python path: before the port.
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "lmw",
                sqlDir: "sql",
                port: 70000,
                dataDir: "relative",
                parentPID: 1,
                cookieSecret: "short"
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .relativeLMWPath("lmw"))
        }
        // A relative SQL dir comes right after the data dir: before the secret.
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: "short"
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .relativeSQLDir("sql"))
        }
    }

    /// The overlay wins over a conflicting `baseEnvironment` key.
    func testOverlayWinsOverBase() throws {
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 4242,
            cookieSecret: validSecret,
            baseEnvironment: ["VW_DATA_DIR": "/x"]
        )
        XCTAssertEqual(spec.environment["VW_DATA_DIR"], "/data")
        XCTAssertEqual(spec.environment["VW_PARENT_PID"], "4242")
        XCTAssertEqual(spec.environment["VW_COOKIE_SECRET"], validSecret)
        XCTAssertEqual(spec.environment["PYTHONUNBUFFERED"], "1")
    }

    /// The app's release reaches the backend as VW_BUILD_VERSION, so the daily
    /// update check (app/updates) knows which release this Mac runs; a value
    /// already in the base environment wins, and nil or "" leaves it out.
    func testBuildVersionPassedThrough() throws {
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3", lmwPath: "/opt/lmw/bin/lmw", sqlDir: "/opt/app/db/sql",
            port: 8000, dataDir: "/data",
            parentPID: 1, cookieSecret: validSecret, buildVersion: "v2026.11.20.1"
        )
        XCTAssertEqual(spec.environment["VW_BUILD_VERSION"], "v2026.11.20.1")
        let pinned = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3", lmwPath: "/opt/lmw/bin/lmw", sqlDir: "/opt/app/db/sql",
            port: 8000, dataDir: "/data",
            parentPID: 1, cookieSecret: validSecret,
            baseEnvironment: ["VW_BUILD_VERSION": "v2026.01.01.1"], buildVersion: "v2026.11.20.1"
        )
        XCTAssertEqual(pinned.environment["VW_BUILD_VERSION"], "v2026.01.01.1")
        let none = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3", lmwPath: "/opt/lmw/bin/lmw", sqlDir: "/opt/app/db/sql",
            port: 8000, dataDir: "/data",
            parentPID: 1, cookieSecret: validSecret, buildVersion: ""
        )
        XCTAssertNil(none.environment["VW_BUILD_VERSION"])
    }

    /// `VW_HF_CACHE_DIR` is set only when `hfCacheDir` is non-nil; with it
    /// nil a base `VW_HF_CACHE_DIR` survives untouched.
    func testHfCacheDirOptional() throws {
        let withCache = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            hfCacheDir: "/models"
        )
        XCTAssertEqual(withCache.environment["VW_HF_CACHE_DIR"], "/models")

        let nilCache = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            hfCacheDir: nil,
            baseEnvironment: ["VW_HF_CACHE_DIR": "/base-cache"]
        )
        XCTAssertEqual(nilCache.environment["VW_HF_CACHE_DIR"], "/base-cache")

        let noBase = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            hfCacheDir: nil
        )
        XCTAssertNil(noBase.environment["VW_HF_CACHE_DIR"])
    }

    /// Unrelated base keys survive; PYTHONPATH and PYTHONHOME are removed.
    func testPythonPathAndHomeRemoved() throws {
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            baseEnvironment: ["HOME": "/Users/ip", "PYTHONPATH": "/nowhere", "PYTHONHOME": "/nowhere2"]
        )
        XCTAssertEqual(spec.environment["HOME"], "/Users/ip")
        XCTAssertNil(spec.environment["PYTHONPATH"])
        XCTAssertNil(spec.environment["PYTHONHOME"])
    }

    /// `redactedDescription` never contains the secret value, shows
    /// `<redacted>` for VW_COOKIE_SECRET, and lists keys sorted ascending.
    func testRedactedDescriptionHidesSecret() throws {
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            baseEnvironment: ["HOME": "/Users/ip"]
        )
        let desc = spec.redactedDescription
        XCTAssertFalse(desc.contains(validSecret), "secret must not appear: \(desc)")
        XCTAssertTrue(desc.contains("<redacted>"))
        XCTAssertTrue(desc.contains("VW_COOKIE_SECRET=<redacted>"))

        // Keys must appear in sorted ascending order.
        let expectedOrder = [
            "HOME=",
            "PYTHONUNBUFFERED=",
            "VW_COOKIE_SECRET=",
            "VW_DATA_DIR=",
            "VW_PARENT_PID=",
        ]
        var lastIndex = -1
        for key in expectedOrder {
            guard let range = desc.range(of: key) else {
                XCTFail("missing key \(key) in \(desc)")
                continue
            }
            let pos = desc.distance(from: desc.startIndex, to: range.lowerBound)
            XCTAssertGreaterThan(pos, lastIndex, "out-of-order key \(key)")
            lastIndex = pos
        }
    }

    /// The overlay sets `LMW_PLATFORM_PROFILE` to `ServerLaunchSpec.platformProfile`
    /// ("apple") even when the base environment is empty.
    func testPlatformProfileIsApple() throws {
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret
        )
        XCTAssertEqual(spec.environment["LMW_PLATFORM_PROFILE"], "apple")
    }

    /// `LMW_PLATFORM_PROFILE` overrides any conflicting `baseEnvironment`
    /// value, including the exact "linux" value and an empty string.
    func testPlatformProfileOverridesBase() throws {
        let linuxBase = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            baseEnvironment: ["LMW_PLATFORM_PROFILE": "linux"]
        )
        XCTAssertEqual(linuxBase.environment["LMW_PLATFORM_PROFILE"], "apple")

        let emptyBase = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            baseEnvironment: ["LMW_PLATFORM_PROFILE": ""]
        )
        XCTAssertEqual(emptyBase.environment["LMW_PLATFORM_PROFILE"], "apple")
    }

    /// `ServerLaunchSpec.platformProfile` is exactly "apple" — one of the
    /// values app/platform_profile.py accepts (linux, apple).
    func testPlatformProfileConstant() {
        XCTAssertEqual(ServerLaunchSpec.platformProfile, "apple")
    }

    /// `redactedDescription` includes the `LMW_PLATFORM_PROFILE=apple` line,
    /// and it sorts BEFORE `PYTHONUNBUFFERED=`.
    func testRedactedDescriptionShowsProfile() throws {
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret
        )
        let desc = spec.redactedDescription
        XCTAssertTrue(desc.contains("LMW_PLATFORM_PROFILE=apple"), "missing profile line: \(desc)")

        let profileRange = desc.range(of: "LMW_PLATFORM_PROFILE=apple")
        let pyRange = desc.range(of: "PYTHONUNBUFFERED=")
        guard let profileRange, let pyRange else {
            XCTFail("missing line in \(desc)")
            return
        }
        let profilePos = desc.distance(from: desc.startIndex, to: profileRange.lowerBound)
        let pyPos = desc.distance(from: desc.startIndex, to: pyRange.lowerBound)
        XCTAssertLessThan(profilePos, pyPos, "LMW_PLATFORM_PROFILE must sort before PYTHONUNBUFFERED")
    }

    /// A valid `shellToken` is injected under `VW_SHELL_TOKEN`.
    func testShellTokenSetInEnvironment() throws {
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            shellToken: validShellToken
        )
        XCTAssertEqual(spec.environment[ShellToken.environmentKey], validShellToken)
    }

    /// With `shellToken` nil the key is absent from the environment.
    func testShellTokenNilLeavesKeyAbsent() throws {
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret
        )
        XCTAssertNil(spec.environment[ShellToken.environmentKey])
    }

    /// With `shellToken` nil a `VW_SHELL_TOKEN` carried by `baseEnvironment`
    /// is stripped so the child never inherits it.
    func testShellTokenNilStripsInheritedBaseValue() throws {
        let inherited = String(repeating: "f", count: 32)
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            baseEnvironment: [ShellToken.environmentKey: inherited],
            shellToken: nil
        )
        XCTAssertNil(spec.environment[ShellToken.environmentKey])
    }

    /// A valid `shellToken` wins over a conflicting `baseEnvironment` value.
    func testShellTokenOverridesBaseValue() throws {
        let baseValue = String(repeating: "c", count: 64)
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            baseEnvironment: [ShellToken.environmentKey: baseValue],
            shellToken: validShellToken
        )
        XCTAssertEqual(spec.environment[ShellToken.environmentKey], validShellToken)
    }

    /// `shellToken` is valid only on 32...256 characters: 31 and 257 throw
    /// `.badShellToken`, while the exact bounds 32 and 256 succeed.
    func testShellTokenLengthBound() {
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret,
                shellToken: String(repeating: "a", count: 31)
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .badShellToken)
        }
        XCTAssertNoThrow(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret,
                shellToken: String(repeating: "a", count: 32)
            )
        )
        XCTAssertNoThrow(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret,
                shellToken: String(repeating: "a", count: 256)
            )
        )
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret,
                shellToken: String(repeating: "a", count: 257)
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .badShellToken)
        }
    }

    /// A `shellToken` containing a space, '=' or a newline is rejected with
    /// `.badShellToken` (each is prefixed to 31 'a' chars to keep the length
    /// valid at 32).
    func testShellTokenInvalidCharThrows() {
        for bad in [" ", "=", "\n"] {
            XCTAssertThrowsError(
                try ServerLaunchSpec.make(
                    pythonPath: "/opt/python/bin/python3",
                    lmwPath: "/opt/lmw/bin/lmw",
                    sqlDir: "/opt/app/db/sql",
                    port: 8000,
                    dataDir: "/data",
                    parentPID: 1,
                    cookieSecret: validSecret,
                    shellToken: bad + String(repeating: "a", count: 31)
                )
            ) { error in
                XCTAssertEqual(error as? LaunchSpecError, .badShellToken)
            }
        }
    }

    /// An empty `shellToken` is not nil and throws `.badShellToken`.
    func testShellTokenEmptyStringThrows() {
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: validSecret,
                shellToken: ""
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .badShellToken)
        }
    }

    /// Validation is ordered: a bad `cookieSecret` AND a bad `shellToken`
    /// report `.badCookieSecret` (the cookie check runs first).
    func testShellTokenValidatedAfterCookieSecret() {
        XCTAssertThrowsError(
            try ServerLaunchSpec.make(
                pythonPath: "/opt/python/bin/python3",
                lmwPath: "/opt/lmw/bin/lmw",
                sqlDir: "/opt/app/db/sql",
                port: 8000,
                dataDir: "/data",
                parentPID: 1,
                cookieSecret: String(repeating: "a", count: 31),
                shellToken: String(repeating: "a", count: 31)
            )
        ) { error in
            XCTAssertEqual(error as? LaunchSpecError, .badCookieSecret)
        }
    }

    /// `redactedDescription` never contains the token value and prints
    /// `VW_SHELL_TOKEN=<redacted>`.
    func testRedactedDescriptionHidesShellToken() throws {
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: validSecret,
            shellToken: validShellToken
        )
        let desc = spec.redactedDescription
        XCTAssertFalse(desc.contains(validShellToken), "token must not appear: \(desc)")
        XCTAssertTrue(desc.contains("VW_SHELL_TOKEN=<redacted>"))
    }

    /// Printing, debug-printing, interpolating or dumping a spec never shows
    /// the shell token or the cookie secret (an XCTest failure message on a
    /// spec is one of these), and still shows the non-secret environment.
    func testPrintableFormsHideShellTokenAndCookieSecret() throws {
        let secret = String(repeating: "s", count: 40)
        let spec = try ServerLaunchSpec.make(
            pythonPath: "/opt/python/bin/python3",
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: secret,
            shellToken: validShellToken
        )
        var dumped = ""
        dump(spec, to: &dumped)
        for text in [String(describing: spec), String(reflecting: spec), "\(spec)", dumped] {
            XCTAssertFalse(text.contains(validShellToken), "shell token leaked in a printable form")
            XCTAssertFalse(text.contains(secret), "cookie secret leaked in a printable form")
            XCTAssertTrue(text.contains("<redacted>"))
            XCTAssertTrue(text.contains("/data"))
        }
    }
}
