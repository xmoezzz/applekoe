import AVFoundation
import AudioToolbox
import Foundation

final class ApplekoeAudioUnit: AUAudioUnit {
    private var inputBus: AUAudioUnitBus
    private var outputBus: AUAudioUnitBus
    private var inputBussesInternal: AUAudioUnitBusArray!
    private var outputBussesInternal: AUAudioUnitBusArray!
    private var paramsTree: AUParameterTree
    private let enabledParam: AUParameter
    private let backendParam: AUParameter

    private let channels: Int = 2
    private let stages: Int = 4

    private var cascade: ApplekoeCascadeHandle?
    private var shuffler: ApplekoeAudioShuffler?
    private var currentCoeffs: [ApplekoeBiquadCoeffsSwift]

    override var inputBusses: AUAudioUnitBusArray { inputBussesInternal }
    override var outputBusses: AUAudioUnitBusArray { outputBussesInternal }
    override var canProcessInPlace: Bool { true }

    override init(componentDescription: AudioComponentDescription, options: AudioComponentInstantiationOptions = []) throws {
        let format = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2)!
        inputBus = try AUAudioUnitBus(format: format)
        outputBus = try AUAudioUnitBus(format: format)

        enabledParam = AUParameterTree.createParameter(
            withIdentifier: "enabled",
            name: "Enabled",
            address: 0,
            min: 0,
            max: 1,
            unit: .boolean,
            unitName: nil,
            flags: [.flag_IsWritable, .flag_IsReadable],
            valueStrings: nil,
            dependentParameters: nil
        )
        enabledParam.value = 1

        backendParam = AUParameterTree.createParameter(
            withIdentifier: "backend",
            name: "Backend",
            address: 1,
            min: 0,
            max: 3,
            unit: .indexed,
            unitName: nil,
            flags: [.flag_IsWritable, .flag_IsReadable],
            valueStrings: ["Auto", "Scalar", "Accelerate", "AMX"],
            dependentParameters: nil
        )
        backendParam.value = 0

        paramsTree = AUParameterTree.createTree(withChildren: [enabledParam, backendParam])
        currentCoeffs = Self.defaultCascade()

        try super.init(componentDescription: componentDescription, options: options)

        inputBussesInternal = AUAudioUnitBusArray(audioUnit: self, busType: .input, busses: [inputBus])
        outputBussesInternal = AUAudioUnitBusArray(audioUnit: self, busType: .output, busses: [outputBus])
        parameterTree = paramsTree

        paramsTree.implementorValueObserver = { [weak self] parameter, value in
            self?.setParameter(parameter.address, value: value)
        }
    }

    override func allocateRenderResources() throws {
        try super.allocateRenderResources()
        let maxFrames = Int(maximumFramesToRender)
        shuffler = ApplekoeAudioShuffler(maxFrames: maxFrames, channels: channels)
        cascade = try ApplekoeCascadeHandle(
            request: requestedBackend(),
            coeffs: currentCoeffs,
            channels: channels,
            maxFrames: maxFrames
        )
    }

    override func deallocateRenderResources() {
        cascade = nil
        shuffler = nil
        super.deallocateRenderResources()
    }

    override var internalRenderBlock: AUInternalRenderBlock {
        return { [weak self] actionFlags, timestamp, frameCount, _, outputData, _, pullInputBlock in
            guard let self else { return kAudio_ParamError }
            guard let outputData else { return kAudio_ParamError }
            guard let pullInputBlock else { return kAudio_ParamError }

            let err = pullInputBlock(actionFlags, timestamp, frameCount, 0, outputData)
            if err != noErr { return err }
            if self.enabledParam.value < 0.5 { return noErr }
            guard let cascade = self.cascade, let shuffler = self.shuffler else { return kAudio_ParamError }

            let abl = UnsafeMutableAudioBufferListPointer(outputData)
            do {
                try shuffler.withSampleMajorBuffer(audioBufferList: abl, frameCount: Int(frameCount), channels: self.channels) { ptr in
                    try cascade.processSampleMajorInPlace(ptr, frames: Int(frameCount))
                }
                return noErr
            } catch {
                return kAudio_ParamError
            }
        }
    }

    private func setParameter(_ address: AUParameterAddress, value: AUValue) {
        switch address {
        case 0:
            enabledParam.value = value
        case 1:
            backendParam.value = value
            rebuildCascadeForBackendChange()
        default:
            break
        }
    }

    private func rebuildCascadeForBackendChange() {
        guard renderResourcesAllocated else { return }
        do {
            cascade = try ApplekoeCascadeHandle(
                request: requestedBackend(),
                coeffs: currentCoeffs,
                channels: channels,
                maxFrames: Int(maximumFramesToRender)
            )
        } catch {
        }
    }

    private func requestedBackend() -> ApplekoeBackendRequestSwift {
        let raw = UInt32(Int(backendParam.value.rounded()))
        return ApplekoeBackendRequestSwift(rawValue: raw) ?? .auto
    }

    static func defaultCascade() -> [ApplekoeBiquadCoeffsSwift] {
        [
            .init(b0: 0.9981, b1: -1.9962, b2: 0.9981, a1: -1.9962, a2: 0.9962),
            .init(b0: 0.9981, b1: -1.9962, b2: 0.9981, a1: -1.9950, a2: 0.9950),
            .init(b0: 0.9912, b1: -1.9824, b2: 0.9912, a1: -1.9801, a2: 0.9847),
            .init(b0: 0.9840, b1: -1.9680, b2: 0.9840, a1: -1.9623, a2: 0.9738),
        ]
    }
}
