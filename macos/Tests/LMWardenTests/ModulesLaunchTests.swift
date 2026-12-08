import XCTest
@testable import LMWarden

/// The bundled engine manifests reach lmw as VW_MODULES_BUNDLED_DIR, and only when the
/// bundle carries them.
final class ModulesLaunchTests: XCTestCase {
    private let bundle = "/Applications/LM Warden.app"

    private func spec(modulesDir: String?, base: [String: String] = [:]) throws -> ServerLaunchSpec {
        try ServerLaunchSpec.make(
            pythonPath: ShellAppDelegate.bundledPythonPath(bundlePath: bundle),
            lmwPath: "/opt/lmw/bin/lmw",
            sqlDir: "/opt/app/db/sql",
            port: 8000,
            dataDir: "/data",
            parentPID: 1,
            cookieSecret: String(repeating: "a", count: 32),
            baseEnvironment: base,
            modulesDir: modulesDir
        )
    }

    func testBundledModulesPathIsResourcesModules() {
        XCTAssertEqual(
            ShellAppDelegate.bundledModulesPath(bundlePath: bundle),
            "/Applications/LM Warden.app/Contents/Resources/modules"
        )
        XCTAssertNil(ShellAppDelegate.bundledModulesDir(bundlePath: bundle, fileExists: { _ in false }))
        XCTAssertEqual(
            ShellAppDelegate.bundledModulesDir(bundlePath: bundle, fileExists: { _ in true }),
            "/Applications/LM Warden.app/Contents/Resources/modules"
        )
    }

    func testModulesDirIsPassedUnderTheLMWKey() throws {
        XCTAssertEqual(ServerLaunchSpec.modulesEnvironmentKey, "VW_MODULES_BUNDLED_DIR")
        let dir = bundle + "/Contents/Resources/modules"
        XCTAssertEqual(try spec(modulesDir: dir).environment["VW_MODULES_BUNDLED_DIR"], dir)
        XCTAssertNil(try spec(modulesDir: nil).environment["VW_MODULES_BUNDLED_DIR"])
    }

    func testNilStripsAnInheritedValueAndAGivenOneWins() throws {
        let base = ["VW_MODULES_BUNDLED_DIR": "/somewhere/else"]
        XCTAssertNil(try spec(modulesDir: nil, base: base).environment["VW_MODULES_BUNDLED_DIR"])
        XCTAssertEqual(try spec(modulesDir: "/x/modules", base: base).environment["VW_MODULES_BUNDLED_DIR"], "/x/modules")
    }

    func testRelativeModulesDirThrows() {
        XCTAssertThrowsError(try spec(modulesDir: "Contents/Resources/modules")) { error in
            XCTAssertEqual(error as? LaunchSpecError, .relativeModulesDir("Contents/Resources/modules"))
        }
    }
}
