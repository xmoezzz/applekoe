import AVFoundation
import SwiftUI

struct ComponentRowView: View {
    let component: AVAudioUnitComponent

    var body: some View {
        VStack(alignment: .leading) {
            Text(component.name).font(.headline)
            Text(component.typeName).font(.caption)
        }
    }
}
