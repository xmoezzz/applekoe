import AudioToolbox
import Foundation

public final class ApplekoeAudioUnitFactory: NSObject, AUAudioUnitFactory, NSExtensionRequestHandling {
    public func createAudioUnit(with componentDescription: AudioComponentDescription) throws -> AUAudioUnit {
        try ApplekoeAudioUnit(componentDescription: componentDescription, options: [])
    }

    public func beginRequest(with context: NSExtensionContext) {
    }
}
