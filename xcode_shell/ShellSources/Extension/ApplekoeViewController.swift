import AppKit
import AudioToolbox

final class ApplekoeViewController: NSViewController {
    override func loadView() {
        let label = NSTextField(labelWithString: "applekoe AUv3 loaded")
        label.alignment = .center
        label.frame = NSRect(x: 0, y: 0, width: 320, height: 80)
        let view = NSView(frame: NSRect(x: 0, y: 0, width: 320, height: 120))
        view.addSubview(label)
        self.view = view
    }
}
