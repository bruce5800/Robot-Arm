// Native camera stream: opens exact AVFoundation unique IDs, never index guesses.
import AVFoundation
import Foundation
import CoreImage
import ImageIO
import UniformTypeIdentifiers

final class StreamOutput: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let camera: [String: Any]
    let context = CIContext(options: nil)
    var sequence = 0
    static let writeLock = NSLock()
    init(_ camera: [String: Any]) { self.camera = camera }
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        let arrival = DispatchTime.now().uptimeNanoseconds
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        var image = CIImage(cvPixelBuffer: buffer)
        let sourceWidth = CVPixelBufferGetWidth(buffer)
        let sourceHeight = CVPixelBufferGetHeight(buffer)
        // macOS may negotiate a larger USB format when starting the session.
        // Make the delivered calibration pixel geometry explicit and invariant.
        let width = camera["width"] as! Int
        let height = camera["height"] as! Int
        image = image.transformed(by: CGAffineTransform(scaleX: Double(width)/Double(sourceWidth),
                                                        y: Double(height)/Double(sourceHeight)))
        let rotation = camera["rotation"] as? Int ?? 0
        let orientation: Int32 = [0: 1, 90: 6, 180: 3, 270: 8][rotation]!
        image = image.oriented(forExifOrientation: orientation)
        guard let cg = context.createCGImage(image, from: image.extent) else { return }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(destination, cg, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { return }
        sequence += 1
        var record: [String: Any] = ["name": camera["name"]!,
            "device_unique_id": camera["device_unique_id"]!, "sequence": sequence,
            "native_arrival_ns": arrival, "native_encoded_ns": DispatchTime.now().uptimeNanoseconds,
            "source_width": sourceWidth, "source_height": sourceHeight,
            "pixel_geometry": "full_frame_resized_before_rotation",
            "width": cg.width, "height": cg.height, "jpeg_base64": (data as Data).base64EncodedString()]
        let pts = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
        let host = CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()))
        if pts.isFinite && host.isFinite && pts >= 0 && host >= 0 {
            record["native_sample_pts_ns"] = Int64(pts * 1_000_000_000)
            record["native_pts_age_ns"] = Int64((host - pts) * 1_000_000_000)
            record["pts_is_sensor_exposure_verified"] = false
        }
        do {
            var encoded = try JSONSerialization.data(withJSONObject: record)
            encoded.append(10)
            Self.writeLock.lock()
            FileHandle.standardOutput.write(encoded)
            Self.writeLock.unlock()
        } catch { fputs("camera frame encode failed\n", stderr) }
    }
}

do {
    guard CommandLine.arguments.count == 3,
          let seconds = Double(CommandLine.arguments[2]), seconds > 0, seconds <= 1800 else {
        throw NSError(domain: "camera", code: 1, userInfo: [NSLocalizedDescriptionKey: "usage: capture_unique_id.swift config.json seconds(1..1800)"])
    }
    let data = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
    let config = try JSONSerialization.jsonObject(with: data) as! [String: Any]
    let cameras = config["cameras"] as! [[String: Any]]
    guard cameras.count == 2,
          Set(cameras.compactMap { $0["device_unique_id"] as? String }).count == 2 else {
        throw NSError(domain: "camera", code: 2, userInfo: [NSLocalizedDescriptionKey: "Two distinct camera unique IDs required"])
    }
    let inventory = AVCaptureDevice.devices(for: .video)
    var sessions: [AVCaptureSession] = []
    var delegates: [StreamOutput] = []
    for camera in cameras {
        let uid = camera["device_unique_id"] as! String
        guard let device = inventory.first(where: { $0.uniqueID == uid }),
              camera["width"] as? Int == 640, camera["height"] as? Int == 480,
              [0, 90, 180, 270].contains(camera["rotation"] as? Int ?? 0) else {
            throw NSError(domain: "camera", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing unique ID or unsupported capture format: \(uid)"])
        }
        let session = AVCaptureSession()
        session.beginConfiguration()
        session.sessionPreset = .vga640x480
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw NSError(domain: "camera", code: 4) }
        session.addInput(input)
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        let delegate = StreamOutput(camera)
        output.setSampleBufferDelegate(delegate, queue: DispatchQueue(label: "camera.\(uid)"))
        guard session.canAddOutput(output) else { throw NSError(domain: "camera", code: 5) }
        session.addOutput(output)
        session.commitConfiguration()
        try device.lockForConfiguration()
        let fps = camera["fps"] as? Int ?? 30
        guard fps > 0,
              let format = device.formats.first(where: { f in
                  let size = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
                  return size.width == 640 && size.height == 480 && f.videoSupportedFrameRateRanges.contains(where: {
                      $0.minFrameRate - 0.01 <= Double(fps) && Double(fps) <= $0.maxFrameRate + 0.01
                  })
              }),
              let range = format.videoSupportedFrameRateRanges.first(where: {
                  $0.minFrameRate - 0.01 <= Double(fps) && Double(fps) <= $0.maxFrameRate + 0.01
              }) else {
            device.unlockForConfiguration()
            throw NSError(domain: "camera", code: 6, userInfo: [NSLocalizedDescriptionKey: "Requested FPS unsupported"])
        }
        device.activeFormat = format
        // Some USB devices advertise nominal 30fps as exactly 30.00003000003.
        let duration = abs(range.minFrameRate-Double(fps)) < 0.01 ? range.maxFrameDuration : CMTime(value: 1, timescale: Int32(fps))
        device.activeVideoMinFrameDuration = duration
        device.activeVideoMaxFrameDuration = duration
        device.unlockForConfiguration()
        sessions.append(session)
        delegates.append(delegate)
    }
    for session in sessions { session.startRunning() }
    RunLoop.current.run(until: Date(timeIntervalSinceNow: seconds))
    for session in sessions { session.stopRunning() }
    withExtendedLifetime(delegates) {}
} catch {
    fputs("native camera error: \(error)\n", stderr)
    exit(1)
}
