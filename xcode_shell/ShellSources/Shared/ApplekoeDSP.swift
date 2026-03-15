import Foundation
import AudioToolbox
import AVFoundation
import ApplekoeCore

public enum ApplekoeBackendRequestSwift: UInt32, CaseIterable, Identifiable {
    case auto = 0
    case scalarRecursive = 1
    case accelerate = 2
    case amxExperimental = 3

    public var id: UInt32 { rawValue }
}

public enum ApplekoeSelectedBackendSwift: UInt32 {
    case unknown = 0
    case scalarRecursive = 1
    case accelerate = 2
    case amxExperimental = 3
}

public enum ApplekoeLayoutSwift: UInt32 {
    case laneMajor = 0
    case sampleMajor = 1
}

public struct ApplekoeBiquadCoeffsSwift: Sendable {
    public var b0: Float
    public var b1: Float
    public var b2: Float
    public var a1: Float
    public var a2: Float

    public init(b0: Float, b1: Float, b2: Float, a1: Float, a2: Float) {
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.a1 = a1
        self.a2 = a2
    }
}

public enum ApplekoeDSPError: Error {
    case createFailed
    case coefficientCountMismatch
    case frameCountTooLarge
    case processFailed
}

public final class ApplekoeCascadeHandle {
    private var raw: OpaquePointer?
    public let channels: Int
    public let maxFrames: Int
    public let stages: Int

    public init(request: ApplekoeBackendRequestSwift,
                coeffs: [ApplekoeBiquadCoeffsSwift],
                channels: Int,
                maxFrames: Int) throws {
        guard channels > 0, maxFrames > 0, !coeffs.isEmpty else {
            throw ApplekoeDSPError.createFailed
        }
        self.channels = channels
        self.maxFrames = maxFrames
        self.stages = coeffs.count
        var flat = Self.flatten(coeffs)
        let handle = flat.withUnsafeMutableBufferPointer { ptr in
            applekoe_cascade_new(
                UInt32(channels),
                UInt32(maxFrames),
                UInt32(coeffs.count),
                ptr.baseAddress,
                ApplekoeBackendRequest(rawValue: request.rawValue)
            )
        }
        guard let handle else { throw ApplekoeDSPError.createFailed }
        self.raw = OpaquePointer(handle)
    }

    deinit {
        if let raw {
            applekoe_cascade_free(UnsafeMutablePointer<ApplekoeCascadeHandle>(raw))
        }
    }

    public func reset() {
        guard let raw else { return }
        applekoe_cascade_reset(UnsafeMutablePointer<ApplekoeCascadeHandle>(raw))
    }

    public func setCoefficients(_ coeffs: [ApplekoeBiquadCoeffsSwift]) throws {
        guard coeffs.count == stages else { throw ApplekoeDSPError.coefficientCountMismatch }
        guard let raw else { throw ApplekoeDSPError.createFailed }
        var flat = Self.flatten(coeffs)
        let ok = flat.withUnsafeMutableBufferPointer { ptr in
            applekoe_cascade_set_coeffs(UnsafeMutablePointer<ApplekoeCascadeHandle>(raw), UInt32(coeffs.count), ptr.baseAddress)
        }
        if !ok { throw ApplekoeDSPError.createFailed }
    }

    public var selectedBackend: ApplekoeSelectedBackendSwift {
        guard let raw else { return .unknown }
        let selected = applekoe_cascade_selected_backend(UnsafePointer<ApplekoeCascadeHandle>(raw))
        return ApplekoeSelectedBackendSwift(rawValue: selected.rawValue) ?? .unknown
    }

    public var preferredLayout: ApplekoeLayoutSwift {
        guard let raw else { return .sampleMajor }
        let layout = applekoe_cascade_preferred_layout(UnsafePointer<ApplekoeCascadeHandle>(raw))
        return ApplekoeLayoutSwift(rawValue: layout.rawValue) ?? .sampleMajor
    }

    public func processSampleMajorInPlace(_ buffer: UnsafeMutablePointer<Float>, frames: Int) throws {
        guard let raw else { throw ApplekoeDSPError.createFailed }
        guard frames <= maxFrames else { throw ApplekoeDSPError.frameCountTooLarge }
        let ok = applekoe_cascade_process_sample_major_in_place(UnsafeMutablePointer<ApplekoeCascadeHandle>(raw), buffer, UInt32(frames))
        if !ok { throw ApplekoeDSPError.processFailed }
    }

    private static func flatten(_ coeffs: [ApplekoeBiquadCoeffsSwift]) -> [Float] {
        var flat: [Float] = []
        flat.reserveCapacity(coeffs.count * 5)
        for c in coeffs {
            flat.append(contentsOf: [c.b0, c.b1, c.b2, c.a1, c.a2])
        }
        return flat
    }
}

public final class ApplekoeAudioShuffler {
    private var sampleMajor: [Float]

    public init(maxFrames: Int, channels: Int) {
        self.sampleMajor = Array(repeating: 0, count: maxFrames * channels)
    }

    public func withSampleMajorBuffer<R>(
        audioBufferList: UnsafeMutableAudioBufferListPointer,
        frameCount: Int,
        channels: Int,
        _ body: (UnsafeMutablePointer<Float>) throws -> R
    ) rethrows -> R {
        precondition(audioBufferList.count == channels)
        let total = frameCount * channels
        precondition(sampleMajor.count >= total)

        for channel in 0 ..< channels {
            let src = audioBufferList[channel].mData!.assumingMemoryBound(to: Float.self)
            for frame in 0 ..< frameCount {
                sampleMajor[frame * channels + channel] = src[frame]
            }
        }

        let result = try sampleMajor.withUnsafeMutableBufferPointer { ptr in
            try body(ptr.baseAddress!)
        }

        for channel in 0 ..< channels {
            let dst = audioBufferList[channel].mData!.assumingMemoryBound(to: Float.self)
            for frame in 0 ..< frameCount {
                dst[frame] = sampleMajor[frame * channels + channel]
            }
        }

        return result
    }
}
