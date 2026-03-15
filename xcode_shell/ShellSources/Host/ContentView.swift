import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var model: AudioHostModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Button("Refresh") { model.refreshComponents() }
                Button("Instantiate applekoe") { model.instantiateFirstApplekoe() }
            }
            Text("Status: \(model.status)")
            List(model.components, id: \.audioComponentDescription.componentSubType) { component in
                ComponentRowView(component: component)
            }
        }
        .padding()
    }
}
