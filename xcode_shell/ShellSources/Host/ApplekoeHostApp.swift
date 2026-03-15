import SwiftUI

@main
struct ApplekoeHostApp: App {
    @StateObject private var model = AudioHostModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
                .frame(minWidth: 720, minHeight: 480)
        }
    }
}
