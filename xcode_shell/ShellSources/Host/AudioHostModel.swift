import AVFoundation
import Foundation

final class AudioHostModel: ObservableObject {
    @Published var components: [AVAudioUnitComponent] = []
    @Published var selectedName: String = ""
    @Published var status: String = "Idle"

    private let manager = AVAudioUnitComponentManager.shared()
    private let engine = AVAudioEngine()

    init() {
        refreshComponents()
    }

    func refreshComponents() {
        let desc = AudioComponentDescription(componentType: kAudioUnitType_Effect,
                                             componentSubType: 0,
                                             componentManufacturer: 0,
                                             componentFlags: 0,
                                             componentFlagsMask: 0)
        components = manager.components(matching: desc)
    }

    func instantiateFirstApplekoe() {
        guard let component = components.first(where: { $0.name.localizedCaseInsensitiveContains("applekoe") }) else {
            status = "applekoe component not found"
            return
        }
        status = "Instantiating \(component.name)"
        AVAudioUnit.instantiate(with: component.audioComponentDescription, options: []) { [weak self] unit, error in
            DispatchQueue.main.async {
                if let error {
                    self?.status = "Instantiate failed: \(error.localizedDescription)"
                    return
                }
                guard let unit else {
                    self?.status = "Instantiate failed: nil unit"
                    return
                }
                self?.selectedName = component.name
                self?.status = "Loaded \(unit.auAudioUnit.componentDescription.componentSubType.fourCCString)"
            }
        }
    }
}

private extension OSType {
    var fourCCString: String {
        let n = self.bigEndian
        let bytes = [
            UInt8((n >> 24) & 0xff),
            UInt8((n >> 16) & 0xff),
            UInt8((n >> 8) & 0xff),
            UInt8(n & 0xff),
        ]
        return String(bytes: bytes, encoding: .macOSRoman) ?? "????"
    }
}
