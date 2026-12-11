// Match the legacy AVFoundation ordering used by OpenCV; enumerate only, do not capture.
import AVFoundation
import Foundation
let cameras = AVCaptureDevice.devices(for: .video).enumerated().map { index, camera in
    ["index": index, "name": camera.localizedName, "unique_id": camera.uniqueID,
     "model": camera.modelID] as [String: Any]
}
let data = try JSONSerialization.data(withJSONObject: cameras, options: [.sortedKeys])
print(String(data: data, encoding: .utf8)!)
