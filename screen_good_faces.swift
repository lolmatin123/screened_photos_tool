import Foundation
import CoreGraphics
import CoreImage
import ImageIO
import Darwin
import Vision

struct Config {
    var maxFacesToCheck = 5
    var thumbnailMaxPixels = 800
    var minFaceLuma: Double = 0.12
    var minFaceBrightPixelRatio: Double = 0.06
    var minImageLuma: Double = 0.08
    var maxImageLuma: Double = 0.92
    var earThreshold: Double = 0.20
    var eyeReviewThreshold: Double = 0.21
    var relativeBlinkDropThreshold: Double = 0.18
    var unambiguousClosedEyeThreshold: Double = 0.145
    var closedEyeThreshold: Double = 0.15
    var groupWindow: Int = 4
    var visualGroupWindow: Int = 16
    var similarityThreshold: Int = 8
    var featurePrintDistanceThreshold: Float = 0.42
    var sharpnessReviewThreshold: Double = 28.0
    var sharpnessDropThreshold: Double = 16.0
    var closeupFaceReviewArea: Double = 0.08
    var autoDropEyeIssues = false
    var minFaceQuality: Double = 0.0
    var keepUndetected = true
    var useOpenVINOEyes = true
    var eyeBackend: String = "none"
    var eyeBackendScript: URL?
    var ocecEyeModel: URL?
    var dumpEyeCrops: URL?
    var debugOutput: URL?
    var feedbackCSV: URL?
    var learnFromLabels: URL?
    var preferencesCSV: URL?
    var reviewPriorityOutput: URL?
    var labelsConverterScript: URL?
    var labelsOutput: URL?
    var decisionsJSONOutput: URL?
    var metadataOutput: URL?
    var enableBurstGrouping = false
    var writeMetadata = false
    var reviewPolicy: String = "balanced"
    var openVINOPython: URL?
    var openVINOEyeScorer: URL?
    var openVINOEyeModel: URL?
    var openVINOClosedDropThreshold: Double = 0.86
    var openVINOClosedReviewThreshold: Double = 0.58
    var openVINOEyeReviewUpperEAR: Double = 0.28
    var adaptiveReview = true
    var maxReviewRatio: Double = 0.15
    var minReviewCount: Int = 12
    var maxReviewCount: Int = 45
    var dryRun = false
    var verbose = false
    var detectRawMissing = false
    var reportOutput: URL?
    var jpegInput: URL?
    var jpegOutput: URL?
    var jpegDropReviewOutput: URL?
    var rawInput: URL?
    var rawOutput: URL?
}

struct Decision {
    let accepted: Bool
    let reason: String
    let code: String
    let review: Bool
    let eyeAspectRatio: Double?
    let faceSharpness: Double?
    let eyeSharpness: Double?
    let faceDetected: Bool
    let finalScore: Double?

    init(
        accepted: Bool,
        reason: String,
        code: String = "keep",
        review: Bool = false,
        eyeAspectRatio: Double? = nil,
        faceSharpness: Double? = nil,
        eyeSharpness: Double? = nil,
        faceDetected: Bool = false,
        finalScore: Double? = nil
    ) {
        self.accepted = accepted
        self.reason = reason
        self.code = code
        self.review = review
        self.eyeAspectRatio = eyeAspectRatio
        self.faceSharpness = faceSharpness
        self.eyeSharpness = eyeSharpness
        self.faceDetected = faceDetected
        self.finalScore = finalScore
    }
}

struct EyeStateFeatures {
    var leftOpenProb: Double?
    var rightOpenProb: Double?
    var leftClosedProb: Double?
    var rightClosedProb: Double?
    var leftVisibleProb: Double?
    var rightVisibleProb: Double?
    var leftValidCrop: Bool
    var rightValidCrop: Bool
    var modelBackend: String?
    var confidence: Double?
    var conflict: Double?
    var validEyeCount: Int
    var notes: [String]
}

struct BurstInfo {
    let groupID: String
    let rank: Int
    let groupSize: Int
    let isBestCandidate: Bool
    let relativeScore: Double
}

struct FeedbackRow {
    let imagePath: String
    let basename: String
    let groupID: String?
    let autoDecision: String?
    let humanLabel: String?
    let humanReason: String?
    let finalScore: Double?
}

struct ScreeningRecord {
    let basename: String
    let filename: String
    let url: URL
    let perceptualHash: UInt64?
    let featurePrint: VNFeaturePrintObservation?
    var decision: Decision
    var eyeState: EyeStateFeatures?
    var burst: BurstInfo?
}

struct ProcessResult {
    let acceptedBasenames: Set<String>
    let records: [ScreeningRecord]
}

struct EyeGeometry {
    let averageEAR: Double
    let leftEAR: Double
    let rightEAR: Double
    let eyeWidthRatio: Double
    let poseRisk: Bool
    let reason: String?
}

let jpegExtensions: Set<String> = ["jpg", "jpeg"]
let rawExtensions: Set<String> = ["nef", "raw", "arw", "cr2", "cr3", "dng", "raf", "orf", "rw2"]
let supportedExtensions = jpegExtensions.union(rawExtensions)
setenv("OS_ACTIVITY_MODE", "disable", 1)
setbuf(stdout, nil)

func eyeAspectRatio(points: [CGPoint]) -> Double {
    guard let first = points.first else { return 1.0 }
    var minX = first.x
    var maxX = first.x
    var minY = first.y
    var maxY = first.y
    for point in points.dropFirst() {
        minX = min(minX, point.x)
        maxX = max(maxX, point.x)
        minY = min(minY, point.y)
        maxY = max(maxY, point.y)
    }

    let width = maxX - minX
    let height = maxY - minY
    guard width > 0 else { return 1.0 }
    let contourRatio = Double(height / width)

    guard points.count >= 6 else {
        return contourRatio
    }
    let vertical1 = hypot(points[1].x - points[5].x, points[1].y - points[5].y)
    let vertical2 = hypot(points[2].x - points[4].x, points[2].y - points[4].y)
    let horizontal = hypot(points[0].x - points[3].x, points[0].y - points[3].y)
    guard horizontal > 0 else {
        return contourRatio
    }
    let legacyRatio = (vertical1 + vertical2) / (2.0 * horizontal)
    return min(contourRatio, legacyRatio)
}

func landmarkPoints(_ region: VNFaceLandmarkRegion2D?) -> [CGPoint] {
    guard let region = region else { return [] }
    return (0..<region.pointCount).map { region.normalizedPoints[$0] }
}

func horizontalSpan(_ points: [CGPoint]) -> Double {
    guard let first = points.first else { return 0 }
    var minX = first.x
    var maxX = first.x
    for point in points.dropFirst() {
        minX = min(minX, point.x)
        maxX = max(maxX, point.x)
    }
    return Double(maxX - minX)
}

func faceAngle(_ number: NSNumber?) -> Double? {
    number?.doubleValue
}

func eyeGeometry(face: VNFaceObservation, leftEyePoints: [CGPoint], rightEyePoints: [CGPoint]) -> EyeGeometry {
    let leftEAR = eyeAspectRatio(points: leftEyePoints)
    let rightEAR = eyeAspectRatio(points: rightEyePoints)
    let avgEAR = (leftEAR + rightEAR) / 2.0

    let leftWidth = horizontalSpan(leftEyePoints)
    let rightWidth = horizontalSpan(rightEyePoints)
    let eyeWidthRatio: Double = {
        guard leftWidth > 0, rightWidth > 0 else { return 0 }
        return min(leftWidth, rightWidth) / max(leftWidth, rightWidth)
    }()

    let yaw = faceAngle(face.yaw)
    let pitch = faceAngle(face.pitch)
    let yawRisk = abs(yaw ?? 0) > 0.35
    let pitchRisk = abs(pitch ?? 0) > 0.35
    let imbalanceRisk = eyeWidthRatio > 0 && eyeWidthRatio < 0.58
    let poseRisk = yawRisk || pitchRisk || imbalanceRisk

    var parts = [String]()
    if let yaw, yawRisk {
        parts.append(String(format: "侧脸 yaw=%.2f", yaw))
    }
    if let pitch, pitchRisk {
        parts.append(String(format: "低头/仰头 pitch=%.2f", pitch))
    }
    if imbalanceRisk {
        parts.append(String(format: "双眼可见度不均 eyeWidthRatio=%.2f", eyeWidthRatio))
    }

    return EyeGeometry(
        averageEAR: avgEAR,
        leftEAR: leftEAR,
        rightEAR: rightEAR,
        eyeWidthRatio: eyeWidthRatio,
        poseRisk: poseRisk,
        reason: parts.isEmpty ? nil : parts.joined(separator: "；")
    )
}

func usage(exitCode: Int32 = 2) -> Never {
    print("""
    Usage:
      ./screen_good_faces --jpeg /path/to/JPEG --raw /path/to/RAW --jpeg-output /path/to/JPEG_screened --raw-output /path/to/screened

    Options:
      --jpeg PATH              JPEG/JPG folder to detect and copy from.
      --raw PATH               Optional RAW/NEF folder. Matching RAW files are copied by basename.
      --jpeg-output PATH       Output folder for accepted JPEG/JPG files.
      --drop-review-output PATH
                               Output folder for JPEGs that are dropped or need review.
      --raw-output PATH        Output folder for accepted matching RAW/NEF files.
      --dry-run                Print counts without copying.
      --verbose                Print per-file KEEP/DROP decisions.
      --detect-raw-missing     Also detect RAW files without accepted matching JPEG. Slower.
      --thumbnail-max 800      Detection thumbnail size.
      --face-luma 0.12         Minimum average face brightness. Higher is stricter.
      --face-bright-ratio 0.06 Minimum ratio of reasonably bright face pixels.
      --image-luma-min 0.08    Reject only if the whole image is extremely dark.
      --image-luma-max 0.92    Reject only if the whole image is extremely bright.
      --ear-threshold 0.20     Borderline blink threshold used for same-group comparison.
      --eye-review-threshold 0.21
                               Keep but review photos with weaker-looking eyes below this threshold.
      --blink-drop-threshold 0.18
                               Drop borderline blink only below this threshold when a better neighbor exists.
      --closed-eye-threshold 0.15
                               Obvious closed-eye threshold. Lower is stricter.
      --group-window 4         Compare borderline photos with nearby numbered photos.
      --visual-group-window 16 Compare visually similar photos within this nearby-number window.
      --similarity-threshold 8 Perceptual hash distance for visually similar photos. Lower is stricter.
      --featureprint-threshold 0.42
                               Apple Vision FeaturePrint distance for similar photos. Lower is stricter.
      --sharpness-review-threshold 28
                               Keep but review photos whose face/eye detail looks soft.
      --sharpness-drop-threshold 16
                               Drop soft photos only below this threshold when a sharper neighbor exists.
      --closeup-face-review-area 0.08
                               Keep but review close-up/cropped faces above this normalized area.
      --auto-drop-eye-issues   Aggressive mode: auto-drop blink/closed-eye candidates with good alternatives.
      --min-face-quality 0.0   Minimum Vision face quality score (0.0-1.0). 0 disables.
      --no-openvino-eyes       Disable OpenVINO open/closed-eye second opinion.
      --openvino-python PATH   Python 3.11 executable for OpenVINO. Defaults to python3.11.
      --openvino-eye-scorer PATH
                               Python scorer script. Defaults to scripts/openvino_eye_scorer.py.
      --openvino-eye-model PATH
                               OpenVINO open-closed-eye model path.
      --openvino-drop-threshold 0.86
                               Drop when OpenVINO says both eyes are confidently closed.
      --openvino-review-threshold 0.58
                               Keep but review borderline OpenVINO closed-eye scores.
      --openvino-review-ear-upper 0.28
                               Review weak-eye photos up to this EAR when OpenVINO also looks suspicious.
      --eye-backend none       Eye-state backend: auto, ocec, openvino, none.
      --eye-backend-script PATH
                               Batch eye-state Python backend. Defaults to scripts/eye_state_backend.py.
      --eye-model PATH         OCEC ONNX model path. Missing weights fall back to OpenVINO.
      --dump-eye-crops PATH    Write aligned eye crops for debugging crop quality.
      --debug-output PATH      Write debug CSV/JSON artifacts to this folder.
      --feedback-csv PATH      Existing labels.csv used for lightweight calibration.
                              .xlsx files exported from this workflow are also accepted.
      --learn-from-labels PATH Append human labels from a labels.csv/xlsx file into preferences.
      --preferences PATH       Long-term photographer preferences CSV.
      --write-metadata         Also write report, labels CSV, decisions JSON, and review priority CSV.
      --review-priority-output PATH
                               Write the next small batch worth manual review.
      --labels-converter-script PATH
                               XLSX-to-CSV helper script. Defaults to scripts/labels_xlsx_to_csv.py.
      --labels-output PATH     labels.csv path to write/update.
      --decisions-json PATH    JSON explanation output path.
      --metadata-output PATH   Folder for screen_report.md, labels.csv, and screen_decisions.json.
      --enable-burst-grouping  Enable burst/similar-photo grouping. Slower, optional.
      --disable-burst-grouping Disable burst/similar-photo grouping.
      --review-policy balanced Review policy: conservative, balanced, strict.
      --no-adaptive-review     Disable self-calibrated review-list trimming.
      --max-review-ratio 0.15  Maximum kept-review photos as a ratio of JPEG count.
      --min-review-count 12    Minimum review budget when there are review candidates.
      --max-review-count 45    Maximum review budget for large folders.
      --report-output PATH     Markdown report listing must-drop and review photo IDs.
      --drop-undetected        Drop photos where no usable face is detected.
      --no-raw                 Only process JPEG/JPG files.

    Output paths are optional:
      --jpeg-output defaults to a sibling folder named JPEG_screened.
      --drop-review-output defaults to a sibling folder named drop&review.
      --raw-output defaults to a folder named raw_screened inside the RAW folder.
      Metadata files are off by default; use --write-metadata or explicit output paths for debugging.

    Example:
      ./screen_good_faces --jpeg /path/to/new/JPEG --raw /path/to/new/RAW --jpeg-output /path/to/JPEG_screened --raw-output /path/to/screened

    Original files are never modified. Accepted images are copied.
    Screening is tuned to remove obvious rejects while keeping side profiles and group photos.
    """)
    exit(exitCode)
}

func parseArgs() -> Config {
    var config = Config()
    var rawWasProvided = false
    var rawOutputWasProvided = false
    var jpegOutputWasProvided = false
    var dropReviewOutputWasProvided = false
    var i = 1
    while i < CommandLine.arguments.count {
        let arg = CommandLine.arguments[i]
        switch arg {
        case "--dry-run":
            config.dryRun = true
        case "--verbose":
            config.verbose = true
        case "--detect-raw-missing":
            config.detectRawMissing = true
        case "--jpeg":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.jpegInput = URL(fileURLWithPath: CommandLine.arguments[i], isDirectory: true)
        case "--raw":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.rawInput = URL(fileURLWithPath: CommandLine.arguments[i], isDirectory: true)
            rawWasProvided = true
        case "--jpeg-output":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.jpegOutput = URL(fileURLWithPath: CommandLine.arguments[i], isDirectory: true)
            jpegOutputWasProvided = true
        case "--drop-review-output":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.jpegDropReviewOutput = URL(fileURLWithPath: CommandLine.arguments[i], isDirectory: true)
            dropReviewOutputWasProvided = true
        case "--raw-output":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.rawOutput = URL(fileURLWithPath: CommandLine.arguments[i], isDirectory: true)
            rawOutputWasProvided = true
        case "--no-raw":
            config.rawInput = nil
            config.rawOutput = nil
            rawWasProvided = false
            rawOutputWasProvided = false
        case "--thumbnail-max":
            i += 1
            guard i < CommandLine.arguments.count, let value = Int(CommandLine.arguments[i]) else { usage() }
            config.thumbnailMaxPixels = value
        case "--face-luma":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.minFaceLuma = value
        case "--face-bright-ratio":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.minFaceBrightPixelRatio = value
        case "--image-luma-min":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.minImageLuma = value
        case "--image-luma-max":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.maxImageLuma = value
        case "--ear-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.earThreshold = value
        case "--eye-review-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.eyeReviewThreshold = value
        case "--blink-drop-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.relativeBlinkDropThreshold = value
        case "--closed-eye-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.closedEyeThreshold = value
        case "--group-window":
            i += 1
            guard i < CommandLine.arguments.count, let value = Int(CommandLine.arguments[i]) else { usage() }
            config.groupWindow = value
        case "--visual-group-window":
            i += 1
            guard i < CommandLine.arguments.count, let value = Int(CommandLine.arguments[i]) else { usage() }
            config.visualGroupWindow = value
        case "--similarity-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Int(CommandLine.arguments[i]) else { usage() }
            config.similarityThreshold = value
        case "--featureprint-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Float(CommandLine.arguments[i]) else { usage() }
            config.featurePrintDistanceThreshold = value
        case "--sharpness-review-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.sharpnessReviewThreshold = value
        case "--sharpness-drop-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.sharpnessDropThreshold = value
        case "--closeup-face-review-area":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.closeupFaceReviewArea = value
        case "--auto-drop-eye-issues":
            config.autoDropEyeIssues = true
        case "--min-face-quality":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.minFaceQuality = value
        case "--no-openvino-eyes":
            config.useOpenVINOEyes = false
        case "--openvino-python":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.openVINOPython = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--openvino-eye-scorer":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.openVINOEyeScorer = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--openvino-eye-model":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.openVINOEyeModel = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--openvino-drop-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.openVINOClosedDropThreshold = value
        case "--openvino-review-threshold":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.openVINOClosedReviewThreshold = value
        case "--openvino-review-ear-upper":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.openVINOEyeReviewUpperEAR = value
        case "--eye-backend":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.eyeBackend = CommandLine.arguments[i].lowercased()
        case "--eye-backend-script":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.eyeBackendScript = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--eye-model":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.ocecEyeModel = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--dump-eye-crops":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.dumpEyeCrops = URL(fileURLWithPath: CommandLine.arguments[i], isDirectory: true)
        case "--debug-output":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.debugOutput = URL(fileURLWithPath: CommandLine.arguments[i], isDirectory: true)
        case "--feedback-csv":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.feedbackCSV = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--learn-from-labels":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.learnFromLabels = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--preferences":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.preferencesCSV = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--write-metadata":
            config.writeMetadata = true
        case "--review-priority-output":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.writeMetadata = true
            config.reviewPriorityOutput = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--labels-converter-script":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.labelsConverterScript = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--labels-output":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.writeMetadata = true
            config.labelsOutput = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--decisions-json":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.writeMetadata = true
            config.decisionsJSONOutput = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--metadata-output":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.writeMetadata = true
            config.metadataOutput = URL(fileURLWithPath: CommandLine.arguments[i], isDirectory: true)
        case "--enable-burst-grouping":
            config.enableBurstGrouping = true
        case "--disable-burst-grouping":
            config.enableBurstGrouping = false
        case "--review-policy":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.reviewPolicy = CommandLine.arguments[i].lowercased()
        case "--no-adaptive-review":
            config.adaptiveReview = false
        case "--max-review-ratio":
            i += 1
            guard i < CommandLine.arguments.count, let value = Double(CommandLine.arguments[i]) else { usage() }
            config.maxReviewRatio = value
        case "--min-review-count":
            i += 1
            guard i < CommandLine.arguments.count, let value = Int(CommandLine.arguments[i]) else { usage() }
            config.minReviewCount = value
        case "--max-review-count":
            i += 1
            guard i < CommandLine.arguments.count, let value = Int(CommandLine.arguments[i]) else { usage() }
            config.maxReviewCount = value
        case "--report-output":
            i += 1
            guard i < CommandLine.arguments.count else { usage() }
            config.writeMetadata = true
            config.reportOutput = URL(fileURLWithPath: CommandLine.arguments[i])
        case "--keep-undetected":
            config.keepUndetected = true
        case "--drop-undetected":
            config.keepUndetected = false
        case "--help", "-h":
            usage(exitCode: 0)
        default:
            print("Unknown argument: \(arg)")
            usage()
        }
        i += 1
    }

    guard let jpegInput = config.jpegInput else {
        print("Missing required option: --jpeg PATH")
        usage()
    }

    if !jpegOutputWasProvided {
        config.jpegOutput = jpegInput.deletingLastPathComponent().appendingPathComponent("JPEG_screened", isDirectory: true)
    }

    if !dropReviewOutputWasProvided {
        config.jpegDropReviewOutput = jpegInput.deletingLastPathComponent().appendingPathComponent("drop&review", isDirectory: true)
    }

    if config.writeMetadata && config.metadataOutput == nil {
        config.metadataOutput = jpegInput.deletingLastPathComponent().appendingPathComponent("screen_metadata", isDirectory: true)
    }
    if config.preferencesCSV == nil {
        let executablePath = CommandLine.arguments[0]
        let executableURL: URL
        if executablePath.hasPrefix("/") {
            executableURL = URL(fileURLWithPath: executablePath)
        } else {
            executableURL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
                .appendingPathComponent(executablePath)
        }
        config.preferencesCSV = executableURL.deletingLastPathComponent()
            .appendingPathComponent("feedback", isDirectory: true)
            .appendingPathComponent("preferences.csv")
    }

    if rawWasProvided && !rawOutputWasProvided, let rawInput = config.rawInput {
        config.rawOutput = rawInput.appendingPathComponent("raw_screened", isDirectory: true)
    }

    let executablePath = CommandLine.arguments[0]
    let executableURL: URL
    if executablePath.hasPrefix("/") {
        executableURL = URL(fileURLWithPath: executablePath)
    } else {
        executableURL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent(executablePath)
    }
    let executableDirectory = executableURL.deletingLastPathComponent()
    if config.openVINOPython == nil {
        config.openVINOPython = URL(fileURLWithPath: "/Users/tan/.local/bin/python3.11")
    }
    if config.openVINOEyeScorer == nil {
        config.openVINOEyeScorer = executableDirectory.appendingPathComponent("scripts/openvino_eye_scorer.py")
    }
    if config.eyeBackendScript == nil {
        config.eyeBackendScript = executableDirectory.appendingPathComponent("scripts/eye_state_backend.py")
    }
    if config.labelsConverterScript == nil {
        config.labelsConverterScript = executableDirectory.appendingPathComponent("scripts/labels_xlsx_to_csv.py")
    }
    if config.openVINOEyeModel == nil {
        config.openVINOEyeModel = executableDirectory.appendingPathComponent("models/public/open-closed-eye-0001/open-closed-eye.onnx")
    }
    if config.writeMetadata && config.labelsOutput == nil {
        config.labelsOutput = config.metadataOutput?.appendingPathComponent("labels.csv")
    }
    if config.writeMetadata && config.decisionsJSONOutput == nil {
        config.decisionsJSONOutput = config.metadataOutput?.appendingPathComponent("screen_decisions.json")
    }
    if config.writeMetadata && config.reviewPriorityOutput == nil {
        config.reviewPriorityOutput = config.metadataOutput?.appendingPathComponent("review_priority.csv")
    }

    if rawOutputWasProvided && config.rawInput == nil {
        print("--raw-output requires --raw unless you remove --raw-output.")
        usage()
    }

    var isDirectory: ObjCBool = false
    guard FileManager.default.fileExists(atPath: jpegInput.path, isDirectory: &isDirectory), isDirectory.boolValue else {
        print("JPEG input folder does not exist: \(jpegInput.path)")
        usage()
    }

    if let rawInput = config.rawInput {
        isDirectory = false
        guard FileManager.default.fileExists(atPath: rawInput.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            print("RAW input folder does not exist: \(rawInput.path)")
            usage()
        }
    }

    return config
}

func imageThumbnail(from url: URL, maxPixels: Int) -> CGImage? {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    let options: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: maxPixels
    ]
    return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
}

func perceptualHash(from url: URL) -> UInt64? {
    guard let image = imageThumbnail(from: url, maxPixels: 128) else { return nil }

    let width = 9
    let height = 8
    let bytesPerPixel = 4
    let bytesPerRow = width * bytesPerPixel
    var pixels = [UInt8](repeating: 0, count: height * bytesPerRow)
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
          ) else {
        return nil
    }

    context.interpolationQuality = .low
    context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

    var hash: UInt64 = 0
    var bit = 0
    for y in 0..<height {
        for x in 0..<(width - 1) {
            let leftOffset = y * bytesPerRow + x * bytesPerPixel
            let rightOffset = y * bytesPerRow + (x + 1) * bytesPerPixel
            let left = 0.2126 * Double(pixels[leftOffset]) + 0.7152 * Double(pixels[leftOffset + 1]) + 0.0722 * Double(pixels[leftOffset + 2])
            let right = 0.2126 * Double(pixels[rightOffset]) + 0.7152 * Double(pixels[rightOffset + 1]) + 0.0722 * Double(pixels[rightOffset + 2])
            if left > right {
                hash |= UInt64(1) << UInt64(bit)
            }
            bit += 1
        }
    }
    return hash
}

func hammingDistance(_ a: UInt64, _ b: UInt64) -> Int {
    Int((a ^ b).nonzeroBitCount)
}

func featurePrint(from url: URL) -> VNFeaturePrintObservation? {
    guard let image = imageThumbnail(from: url, maxPixels: 768) else { return nil }
    let request = VNGenerateImageFeaturePrintRequest()
    request.usesCPUOnly = true
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    do {
        try handler.perform([request])
        return request.results?.first as? VNFeaturePrintObservation
    } catch {
        return nil
    }
}

func featurePrintDistance(_ a: VNFeaturePrintObservation, _ b: VNFeaturePrintObservation) -> Float? {
    var distance: Float = 0
    do {
        try a.computeDistance(&distance, to: b)
        return distance
    } catch {
        return nil
    }
}

func faceBrightness(in cgImage: CGImage, faceBox: CGRect) -> (mean: Double, brightRatio: Double)? {
    let width = cgImage.width
    let height = cgImage.height
    guard width > 0, height > 0 else { return nil }

    let bytesPerPixel = 4
    let bytesPerRow = width * bytesPerPixel
    var pixels = [UInt8](repeating: 0, count: height * bytesPerRow)
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
          ) else {
        return nil
    }

    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

    let x0 = max(0, min(width - 1, Int(faceBox.minX)))
    let x1 = max(0, min(width, Int(faceBox.maxX)))
    let y0 = max(0, min(height - 1, Int(faceBox.minY)))
    let y1 = max(0, min(height, Int(faceBox.maxY)))
    guard x1 > x0, y1 > y0 else { return nil }

    var total = 0.0
    var bright = 0
    var count = 0
    let stepX = max(1, (x1 - x0) / 80)
    let stepY = max(1, (y1 - y0) / 80)

    var y = y0
    while y < y1 {
        var x = x0
        while x < x1 {
            let offset = y * bytesPerRow + x * bytesPerPixel
            let r = Double(pixels[offset]) / 255.0
            let g = Double(pixels[offset + 1]) / 255.0
            let b = Double(pixels[offset + 2]) / 255.0
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            total += luma
            if luma >= 0.30 {
                bright += 1
            }
            count += 1
            x += stepX
        }
        y += stepY
    }

    guard count > 0 else { return nil }
    return (total / Double(count), Double(bright) / Double(count))
}

func imageBrightness(in cgImage: CGImage) -> (mean: Double, brightRatio: Double, clippedRatio: Double)? {
    let width = cgImage.width
    let height = cgImage.height
    guard width > 0, height > 0 else { return nil }

    let bytesPerPixel = 4
    let bytesPerRow = width * bytesPerPixel
    var pixels = [UInt8](repeating: 0, count: height * bytesPerRow)
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
          ) else {
        return nil
    }

    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

    var total = 0.0
    var bright = 0
    var clipped = 0
    var count = 0
    let stepX = max(1, width / 120)
    let stepY = max(1, height / 120)

    var y = 0
    while y < height {
        var x = 0
        while x < width {
            let offset = y * bytesPerRow + x * bytesPerPixel
            let r = Double(pixels[offset]) / 255.0
            let g = Double(pixels[offset + 1]) / 255.0
            let b = Double(pixels[offset + 2]) / 255.0
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            total += luma
            if luma >= 0.30 {
                bright += 1
            }
            if luma >= 0.98 {
                clipped += 1
            }
            count += 1
            x += stepX
        }
        y += stepY
    }

    guard count > 0 else { return nil }
    return (total / Double(count), Double(bright) / Double(count), Double(clipped) / Double(count))
}

func lumaPixels(in cgImage: CGImage) -> (pixels: [Double], width: Int, height: Int)? {
    let width = cgImage.width
    let height = cgImage.height
    guard width > 2, height > 2 else { return nil }

    let bytesPerPixel = 4
    let bytesPerRow = width * bytesPerPixel
    var rgba = [UInt8](repeating: 0, count: height * bytesPerRow)
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
          ) else {
        return nil
    }

    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

    var luma = [Double](repeating: 0, count: width * height)
    for y in 0..<height {
        for x in 0..<width {
            let offset = y * bytesPerRow + x * bytesPerPixel
            luma[y * width + x] =
                0.2126 * Double(rgba[offset]) +
                0.7152 * Double(rgba[offset + 1]) +
                0.0722 * Double(rgba[offset + 2])
        }
    }
    return (luma, width, height)
}

func laplacianSharpness(luma: [Double], width: Int, height: Int, rect: CGRect) -> Double? {
    let x0 = max(1, min(width - 2, Int(rect.minX.rounded(.down))))
    let x1 = max(1, min(width - 1, Int(rect.maxX.rounded(.up))))
    let y0 = max(1, min(height - 2, Int(rect.minY.rounded(.down))))
    let y1 = max(1, min(height - 1, Int(rect.maxY.rounded(.up))))
    guard x1 > x0 + 2, y1 > y0 + 2 else { return nil }

    let maxSamples = 12000
    let area = (x1 - x0) * (y1 - y0)
    let step = max(1, Int(sqrt(Double(area) / Double(maxSamples))))
    var values = [Double]()
    values.reserveCapacity(min(area, maxSamples))

    var y = y0
    while y < y1 {
        var x = x0
        while x < x1 {
            let center = luma[y * width + x]
            let laplacian =
                luma[(y - 1) * width + x] +
                luma[(y + 1) * width + x] +
                luma[y * width + x - 1] +
                luma[y * width + x + 1] -
                4.0 * center
            values.append(laplacian)
            x += step
        }
        y += step
    }

    guard !values.isEmpty else { return nil }
    let mean = values.reduce(0, +) / Double(values.count)
    let variance = values.reduce(0) { $0 + pow($1 - mean, 2) } / Double(values.count)
    return variance
}

func imagePoint(from landmark: CGPoint, face: VNFaceObservation, imageWidth: Int, imageHeight: Int) -> CGPoint {
    let box = face.boundingBox
    let x = (box.minX + landmark.x * box.width) * CGFloat(imageWidth)
    let y = (1.0 - (box.minY + landmark.y * box.height)) * CGFloat(imageHeight)
    return CGPoint(x: x, y: y)
}

func expandedRect(containing points: [CGPoint], padding: CGFloat, limit: CGRect) -> CGRect? {
    guard let first = points.first else { return nil }
    var minX = first.x
    var maxX = first.x
    var minY = first.y
    var maxY = first.y
    for point in points.dropFirst() {
        minX = min(minX, point.x)
        maxX = max(maxX, point.x)
        minY = min(minY, point.y)
        maxY = max(maxY, point.y)
    }
    let width = max(1, maxX - minX)
    let height = max(1, maxY - minY)
    let rect = CGRect(
        x: minX - width * padding,
        y: minY - height * padding,
        width: width * (1 + padding * 2),
        height: height * (1 + padding * 2)
    )
    let clipped = rect.intersection(limit)
    guard !clipped.isNull, clipped.width > 2, clipped.height > 2 else { return nil }
    return clipped
}

struct OpenVINOEyeScore {
    let closed: [Double]
    let averageClosed: Double
    let maxClosed: Double
    let minClosed: Double
}

struct EyeCropEntry {
    let id: String
    let recordIndex: Int
    let side: String
    let url: URL
    let validCrop: Bool
}

var cachedAlignedEyeCropsByPath = [String: [URL]]()

struct EyeBackendScore {
    let openProb: Double?
    let closedProb: Double?
    let visibleProb: Double?
    let validCrop: Bool
    let backend: String?
    let error: String?
}

func writePNG(_ image: CGImage, to url: URL) -> Bool {
    guard let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else {
        return false
    }
    CGImageDestinationAddImage(destination, image, nil)
    return CGImageDestinationFinalize(destination)
}

func jsonEscaped(_ value: String) -> String {
    var result = ""
    for scalar in value.unicodeScalars {
        switch scalar {
        case "\"":
            result += "\\\""
        case "\\":
            result += "\\\\"
        case "\n":
            result += "\\n"
        case "\r":
            result += "\\r"
        case "\t":
            result += "\\t"
        default:
            result.unicodeScalars.append(scalar)
        }
    }
    return result
}

func alignedEyeCrop(
    cgImage: CGImage,
    imagePoints: [CGPoint],
    outputSize: Int = 64,
    padding: CGFloat = 2.4
) -> CGImage? {
    guard imagePoints.count >= 2 else { return nil }
    let sortedByX = imagePoints.sorted { $0.x < $1.x }
    guard let leftCorner = sortedByX.first,
          let rightCorner = sortedByX.last else { return nil }

    let center = CGPoint(
        x: imagePoints.reduce(0) { $0 + $1.x } / CGFloat(imagePoints.count),
        y: imagePoints.reduce(0) { $0 + $1.y } / CGFloat(imagePoints.count)
    )
    let eyeWidth = max(8, hypot(rightCorner.x - leftCorner.x, rightCorner.y - leftCorner.y))
    let cropWidth = eyeWidth * padding
    let angle = atan2(rightCorner.y - leftCorner.y, rightCorner.x - leftCorner.x)

    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(
            data: nil,
            width: outputSize,
            height: outputSize,
            bitsPerComponent: 8,
            bytesPerRow: outputSize * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
          ) else {
        return nil
    }

    context.interpolationQuality = .high
    context.setFillColor(CGColor(gray: 0, alpha: 1))
    context.fill(CGRect(x: 0, y: 0, width: outputSize, height: outputSize))
    context.translateBy(x: CGFloat(outputSize) / 2.0, y: CGFloat(outputSize) / 2.0)
    context.rotate(by: -angle)
    let scale = CGFloat(outputSize) / cropWidth
    context.scaleBy(x: scale, y: scale)
    context.translateBy(x: -center.x, y: -center.y)
    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: cgImage.width, height: cgImage.height))
    return context.makeImage()
}

func eyeCropOutputURL(config: Config, basename: String, side: String) -> URL {
    if let dump = config.dumpEyeCrops {
        return dump.appendingPathComponent("\(basename)_\(side)_eye.png")
    }
    return FileManager.default.temporaryDirectory
        .appendingPathComponent("screen_good_faces_eye_\(basename)_\(side)_\(UUID().uuidString).png")
}

func writeAlignedEyeCrop(
    cgImage: CGImage,
    face: VNFaceObservation,
    points: [CGPoint],
    side: String,
    basename: String,
    config: Config
) -> URL? {
    let imagePoints = points.map {
        imagePoint(from: $0, face: face, imageWidth: cgImage.width, imageHeight: cgImage.height)
    }
    guard let crop = alignedEyeCrop(cgImage: cgImage, imagePoints: imagePoints) else {
        return nil
    }
    let url = eyeCropOutputURL(config: config, basename: basename, side: side)
    do {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    } catch {
        return nil
    }
    return writePNG(crop, to: url) ? url : nil
}

func cacheAlignedEyeCropsIfNeeded(
    cgImage: CGImage,
    face: VNFaceObservation,
    leftEyePoints: [CGPoint],
    rightEyePoints: [CGPoint],
    sourceURL: URL?,
    config: Config
) {
    guard config.useOpenVINOEyes,
          config.eyeBackend != "none",
          let sourceURL else {
        return
    }
    let key = sourceURL.path
    guard cachedAlignedEyeCropsByPath[key] == nil else {
        return
    }

    let basename = sourceURL.deletingPathExtension().lastPathComponent
    var urls = [URL]()
    if let leftURL = writeAlignedEyeCrop(cgImage: cgImage, face: face, points: leftEyePoints, side: "left", basename: basename, config: config) {
        urls.append(leftURL)
    }
    if let rightURL = writeAlignedEyeCrop(cgImage: cgImage, face: face, points: rightEyePoints, side: "right", basename: basename, config: config) {
        urls.append(rightURL)
    }
    if !urls.isEmpty {
        cachedAlignedEyeCropsByPath[key] = urls
    }
}

func cachedEyeCropEntries(for record: ScreeningRecord, recordIndex: Int) -> [EyeCropEntry] {
    guard let urls = cachedAlignedEyeCropsByPath[record.url.path] else {
        return []
    }
    return urls.map { url in
        let name = url.deletingPathExtension().lastPathComponent.lowercased()
        let side = name.contains("_left_") ? "left" : (name.contains("_right_") ? "right" : "eye")
        return EyeCropEntry(
            id: "\(recordIndex):\(side)",
            recordIndex: recordIndex,
            side: side,
            url: url,
            validCrop: true
        )
    }
}

func eyeCropURLs(cgImage: CGImage, face: VNFaceObservation, leftEyePoints: [CGPoint], rightEyePoints: [CGPoint]) -> [URL] {
    let limit = CGRect(x: 0, y: 0, width: cgImage.width, height: cgImage.height)
    let eyePointSets = [leftEyePoints, rightEyePoints]
    var urls = [URL]()

    for points in eyePointSets {
        let imagePoints = points.map {
            imagePoint(from: $0, face: face, imageWidth: cgImage.width, imageHeight: cgImage.height)
        }
        guard let rect = expandedRect(containing: imagePoints, padding: 1.35, limit: limit),
              let crop = cgImage.cropping(to: rect.integral) else {
            continue
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("screen_good_faces_eye_\(UUID().uuidString).png")
        if writePNG(crop, to: url) {
            urls.append(url)
        }
    }

    return urls
}

func heuristicEyeCropURLs(cgImage: CGImage, face: VNFaceObservation) -> [URL] {
    let faceRect = visionFaceBox(face, imageWidth: cgImage.width, imageHeight: cgImage.height)
    guard faceRect.width >= 20, faceRect.height >= 20 else {
        return []
    }

    let eyeWidth = faceRect.width * 0.34
    let eyeHeight = faceRect.height * 0.22
    let eyeY = faceRect.minY + faceRect.height * 0.30
    let centers = [
        CGPoint(x: faceRect.minX + faceRect.width * 0.35, y: eyeY + eyeHeight / 2),
        CGPoint(x: faceRect.minX + faceRect.width * 0.65, y: eyeY + eyeHeight / 2)
    ]
    let limit = CGRect(x: 0, y: 0, width: cgImage.width, height: cgImage.height)
    var urls = [URL]()

    for center in centers {
        let rect = CGRect(
            x: center.x - eyeWidth / 2,
            y: center.y - eyeHeight / 2,
            width: eyeWidth,
            height: eyeHeight
        ).intersection(limit).integral
        guard !rect.isNull, rect.width > 4, rect.height > 4,
              let crop = cgImage.cropping(to: rect) else {
            continue
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("screen_good_faces_eye_\(UUID().uuidString).png")
        if writePNG(crop, to: url) {
            urls.append(url)
        }
    }

    return urls
}

func collectEyeCrops(for record: ScreeningRecord, recordIndex: Int, config: Config) -> [EyeCropEntry] {
    guard config.useOpenVINOEyes || config.eyeBackend != "none",
          let cgImage = imageThumbnail(from: record.url, maxPixels: config.thumbnailMaxPixels),
          let faces = try? faceObservationsWithVision(cgImage: cgImage, sourceURL: record.url),
          let face = faces.sorted(by: {
              ($0.boundingBox.width * $0.boundingBox.height) > ($1.boundingBox.width * $1.boundingBox.height)
          }).first,
          let landmarks = face.landmarks else {
        return []
    }

    let left = landmarkPoints(landmarks.leftEye)
    let right = landmarkPoints(landmarks.rightEye)
    var entries = [EyeCropEntry]()

    if left.count >= 6,
       let url = writeAlignedEyeCrop(cgImage: cgImage, face: face, points: left, side: "left", basename: record.basename, config: config) {
        entries.append(EyeCropEntry(id: "\(recordIndex):left", recordIndex: recordIndex, side: "left", url: url, validCrop: true))
    }
    if right.count >= 6,
       let url = writeAlignedEyeCrop(cgImage: cgImage, face: face, points: right, side: "right", basename: record.basename, config: config) {
        entries.append(EyeCropEntry(id: "\(recordIndex):right", recordIndex: recordIndex, side: "right", url: url, validCrop: true))
    }

    return entries
}

func writeEyeManifest(_ entries: [EyeCropEntry]) -> URL? {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("screen_good_faces_eye_manifest_\(UUID().uuidString).json")
    var lines = ["{\"crops\":["]
    for (index, entry) in entries.enumerated() {
        let comma = index == entries.count - 1 ? "" : ","
        lines.append(
            "{\"id\":\"\(jsonEscaped(entry.id))\",\"path\":\"\(jsonEscaped(entry.url.path))\",\"side\":\"\(jsonEscaped(entry.side))\"}\(comma)"
        )
    }
    lines.append("]}")
    do {
        try lines.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
        return url
    } catch {
        return nil
    }
}

func runBatchEyeBackend(entries: [EyeCropEntry], config: Config) -> [String: EyeBackendScore] {
    guard !entries.isEmpty,
          config.useOpenVINOEyes,
          config.eyeBackend != "none",
          let python = config.openVINOPython,
          let backendScript = config.eyeBackendScript,
          FileManager.default.fileExists(atPath: python.path),
          FileManager.default.fileExists(atPath: backendScript.path),
          let manifest = writeEyeManifest(entries) else {
        return [:]
    }
    defer { try? FileManager.default.removeItem(at: manifest) }

    let process = Process()
    process.executableURL = python
    var args = [
        backendScript.path,
        "--backend", config.eyeBackend,
        "--manifest", manifest.path
    ]
    if let openVINOModel = config.openVINOEyeModel {
        args += ["--openvino-model", openVINOModel.path]
    }
    if let ocecModel = config.ocecEyeModel {
        args += ["--ocec-model", ocecModel.path]
    }
    process.arguments = args

    let stdout = Pipe()
    let stderr = Pipe()
    process.standardOutput = stdout
    process.standardError = stderr

    do {
        try process.run()
        process.waitUntilExit()
    } catch {
        if config.verbose {
            print("EYE_BACKEND process failed: \(error.localizedDescription)")
        }
        return [:]
    }

    guard process.terminationStatus == 0 else {
        if config.verbose {
            let data = stderr.fileHandleForReading.readDataToEndOfFile()
            print("EYE_BACKEND exited \(process.terminationStatus): \(String(data: data, encoding: .utf8) ?? "")")
        }
        return [:]
    }

    let data = stdout.fileHandleForReading.readDataToEndOfFile()
    guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let resultObjects = object["results"] as? [[String: Any]] else {
        if config.verbose {
            print("EYE_BACKEND invalid output: \(String(data: data, encoding: .utf8) ?? "")")
        }
        return [:]
    }

    var scores = [String: EyeBackendScore]()
    for item in resultObjects {
        guard let id = item["id"] as? String else { continue }
        let open = (item["open_probability"] as? NSNumber)?.doubleValue
        let closed = (item["closed_probability"] as? NSNumber)?.doubleValue
        let visible = (item["visibility"] as? NSNumber)?.doubleValue
        let valid = (item["valid_crop"] as? Bool) ?? (open != nil || closed != nil)
        scores[id] = EyeBackendScore(
            openProb: open,
            closedProb: closed,
            visibleProb: visible,
            validCrop: valid,
            backend: item["backend"] as? String,
            error: item["error"] as? String
        )
    }
    return scores
}

func openVINOEyeScore(cropURLs: [URL], config: Config) -> OpenVINOEyeScore? {
    guard config.useOpenVINOEyes,
          cropURLs.count >= 2,
          let python = config.openVINOPython,
          let scorer = config.openVINOEyeScorer,
          let model = config.openVINOEyeModel else {
        return nil
    }

    let fm = FileManager.default
    guard fm.fileExists(atPath: python.path),
          fm.fileExists(atPath: scorer.path),
          fm.fileExists(atPath: model.path) else {
        if config.verbose {
            print("OPENVINO skip missing path python=\(python.path) scorer=\(scorer.path) model=\(model.path)")
        }
        return nil
    }

    let process = Process()
    process.executableURL = python
    process.arguments = [
        scorer.path,
        "--model", model.path,
        "--crops"
    ] + cropURLs.map { $0.path }

    let stdout = Pipe()
    let stderr = Pipe()
    process.standardOutput = stdout
    process.standardError = stderr

    do {
        try process.run()
        process.waitUntilExit()
    } catch {
        if config.verbose {
            print("OPENVINO process failed: \(error.localizedDescription)")
        }
        return nil
    }

    guard process.terminationStatus == 0 else {
        if config.verbose {
            let data = stderr.fileHandleForReading.readDataToEndOfFile()
            let message = String(data: data, encoding: .utf8) ?? ""
            print("OPENVINO exited \(process.terminationStatus): \(message)")
        }
        return nil
    }

    let data = stdout.fileHandleForReading.readDataToEndOfFile()
    guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let closedValues = object["closed"] as? [Any] else {
        if config.verbose {
            let text = String(data: data, encoding: .utf8) ?? ""
            print("OPENVINO invalid output: \(text)")
        }
        return nil
    }

    let closed = closedValues.compactMap { value -> Double? in
        if let number = value as? NSNumber {
            return number.doubleValue
        }
        return nil
    }
    guard closed.count >= 2 else {
        return nil
    }

    let average = (object["avg_closed"] as? NSNumber)?.doubleValue ?? (closed.reduce(0, +) / Double(closed.count))
    let maxClosed = (object["max_closed"] as? NSNumber)?.doubleValue ?? (closed.max() ?? average)
    let minClosed = (object["min_closed"] as? NSNumber)?.doubleValue ?? (closed.min() ?? average)
    return OpenVINOEyeScore(closed: closed, averageClosed: average, maxClosed: maxClosed, minClosed: minClosed)
}

func openVINOEyeDecision(score: OpenVINOEyeScore, geometry: EyeGeometry?, faceSharpness: Double?, config: Config) -> Decision? {
    let avgEAR = geometry?.averageEAR
    guard let avgEAR else {
        if score.averageClosed >= 0.93 {
            return Decision(
                accepted: true,
                reason: String(format: "保留但建议人工审查：检测到人脸但眼部关键点缺失，OpenVINO高闭眼分 closedAvg=%.2f", score.averageClosed),
                code: "openVINOEyeReview",
                review: true,
                faceSharpness: faceSharpness,
                faceDetected: true
            )
        }
        return nil
    }

    if geometry?.poseRisk != true &&
        avgEAR < config.relativeBlinkDropThreshold &&
        score.averageClosed >= 0.86 &&
        score.minClosed >= 0.78 {
        return Decision(
            accepted: false,
            reason: String(format: "剔除：明显闭眼/眨眼 EAR=%.3f 且 OpenVINO闭眼分=%.2f", avgEAR, score.averageClosed),
            code: "openVINORelativeClosedEye",
            eyeAspectRatio: avgEAR,
            faceSharpness: faceSharpness,
            faceDetected: true
        )
    }

    let pairedClosedFloor = max(0.0, config.openVINOClosedDropThreshold - 0.14)
    if geometry?.poseRisk != true &&
        score.minClosed >= pairedClosedFloor &&
        score.averageClosed >= config.openVINOClosedDropThreshold {
        return Decision(
            accepted: false,
            reason: String(format: "剔除：OpenVINO判断双眼高概率闭眼 closedAvg=%.2f closedMin=%.2f", score.averageClosed, score.minClosed),
            code: "openVINOClosedEye",
            eyeAspectRatio: avgEAR,
            faceSharpness: faceSharpness,
            faceDetected: true
        )
    }

    if avgEAR < config.openVINOEyeReviewUpperEAR &&
        (score.averageClosed >= config.openVINOClosedReviewThreshold ||
        score.maxClosed >= min(0.98, config.openVINOClosedDropThreshold - 0.04)) {
        return Decision(
            accepted: true,
            reason: String(format: "保留但建议人工审查：疑似闭眼/半闭眼 EAR=%.3f OpenVINO=%.2f", avgEAR, score.averageClosed),
            code: "openVINOEyeReview",
            review: true,
            eyeAspectRatio: avgEAR,
            faceSharpness: faceSharpness,
            faceDetected: true
        )
    }

    return nil
}

func rotatedImage(_ image: CGImage, quarterTurns: Int) -> CGImage? {
    let turns = ((quarterTurns % 4) + 4) % 4
    if turns == 0 {
        return image
    }

    let sourceWidth = image.width
    let sourceHeight = image.height
    let outputWidth = turns == 1 || turns == 3 ? sourceHeight : sourceWidth
    let outputHeight = turns == 1 || turns == 3 ? sourceWidth : sourceHeight
    let bytesPerPixel = 4
    let bytesPerRow = outputWidth * bytesPerPixel

    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(
            data: nil,
            width: outputWidth,
            height: outputHeight,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
          ) else {
        return nil
    }

    switch turns {
    case 1:
        context.translateBy(x: CGFloat(outputWidth), y: 0)
        context.rotate(by: .pi / 2)
    case 2:
        context.translateBy(x: CGFloat(outputWidth), y: CGFloat(outputHeight))
        context.rotate(by: .pi)
    case 3:
        context.translateBy(x: 0, y: CGFloat(outputHeight))
        context.rotate(by: -.pi / 2)
    default:
        break
    }

    context.draw(image, in: CGRect(x: 0, y: 0, width: sourceWidth, height: sourceHeight))
    return context.makeImage()
}

func visionFaceBox(_ observation: VNFaceObservation, imageWidth: Int, imageHeight: Int) -> CGRect {
    let box = observation.boundingBox
    return CGRect(
        x: box.minX * CGFloat(imageWidth),
        y: (1.0 - box.maxY) * CGFloat(imageHeight),
        width: box.width * CGFloat(imageWidth),
        height: box.height * CGFloat(imageHeight)
    ).integral
}

func intersectionOverUnion(_ a: CGRect, _ b: CGRect) -> Double {
    let intersection = a.intersection(b)
    guard !intersection.isNull, intersection.width > 0, intersection.height > 0 else { return 0 }
    let intersectionArea = Double(intersection.width * intersection.height)
    let unionArea = Double(a.width * a.height + b.width * b.height) - intersectionArea
    guard unionArea > 0 else { return 0 }
    return intersectionArea / unionArea
}

func visionQualityMap(cgImage: CGImage, faceBoxes: [UUID: CGRect]) -> [UUID: Float] {
    guard !faceBoxes.isEmpty else { return [:] }

    let requestHandler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
    let qualityRequest = VNDetectFaceCaptureQualityRequest()
    qualityRequest.usesCPUOnly = true

    do {
        try requestHandler.perform([qualityRequest])
    } catch {
        return [:]
    }

    var map = [UUID: Float]()
    for qualityFace in qualityRequest.results ?? [] {
        let qualityBox = visionFaceBox(qualityFace, imageWidth: cgImage.width, imageHeight: cgImage.height)
        guard let bestMatch = faceBoxes.max(by: {
            intersectionOverUnion($0.value, qualityBox) < intersectionOverUnion($1.value, qualityBox)
        }) else {
            continue
        }

        if intersectionOverUnion(bestMatch.value, qualityBox) >= 0.50 {
            map[bestMatch.key] = qualityFace.faceCaptureQuality ?? 0
        }
    }
    return map
}

func closeupReviewReason(face: VNFaceObservation, config: Config) -> String? {
    let box = face.boundingBox
    let area = Double(box.width * box.height)
    guard area >= config.closeupFaceReviewArea else {
        return nil
    }

    return String(
        format: "保留但建议人工审查：近景/裁切脸 faceArea=%.3f (复核阈值=%.3f)",
        area,
        config.closeupFaceReviewArea
    )
}

func faceObservationsWithVision(cgImage: CGImage, sourceURL: URL?) throws -> [VNFaceObservation] {
    func hasEyeLandmarks(_ face: VNFaceObservation) -> Bool {
        guard let landmarks = face.landmarks else {
            return false
        }
        return (landmarks.leftEye?.pointCount ?? 0) >= 6 && (landmarks.rightEye?.pointCount ?? 0) >= 6
    }

    func observations(using handler: VNImageRequestHandler) throws -> [VNFaceObservation] {
        let landmarksRequest = VNDetectFaceLandmarksRequest()
        landmarksRequest.usesCPUOnly = true
        do {
            try handler.perform([landmarksRequest])
            let faces = landmarksRequest.results ?? []
            if !faces.isEmpty {
                return faces
            }
        } catch {
        }

        let rectanglesRequest = VNDetectFaceRectanglesRequest()
        rectanglesRequest.usesCPUOnly = true
        try handler.perform([rectanglesRequest])
        let rectangles = rectanglesRequest.results ?? []
        guard !rectangles.isEmpty else {
            return []
        }

        let landmarksRequestWithFaces = VNDetectFaceLandmarksRequest()
        landmarksRequestWithFaces.usesCPUOnly = true
        landmarksRequestWithFaces.inputFaceObservations = rectangles
        do {
            try handler.perform([landmarksRequestWithFaces])
            return landmarksRequestWithFaces.results ?? rectangles
        } catch {
            return rectangles
        }
    }

    var fallbackFaces = [VNFaceObservation]()
    if let sourceURL {
        let urlHandler = VNImageRequestHandler(url: sourceURL, options: [:])
        if let faces = try? observations(using: urlHandler), !faces.isEmpty {
            if faces.contains(where: hasEyeLandmarks) {
                return faces
            }
            fallbackFaces = faces
        }
    }

    let cgFaces = try observations(using: VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:]))
    if !cgFaces.isEmpty {
        return cgFaces
    }
    return fallbackFaces
}

func detectFacesWithVision(cgImage: CGImage, sourceURL: URL? = nil, config: Config) -> Decision {
    let faceObservations: [VNFaceObservation]
    do {
        faceObservations = try faceObservationsWithVision(cgImage: cgImage, sourceURL: sourceURL)
    } catch {
        if config.keepUndetected {
            return Decision(accepted: true, reason: "保留待比较：Vision检测失败", code: "undetected", review: true)
        }
        return Decision(accepted: false, reason: "剔除：Vision检测失败", code: "undetected")
    }

    guard !faceObservations.isEmpty else {
        if config.keepUndetected {
            return Decision(accepted: true, reason: "保留待比较：未检测到可用人脸", code: "undetected", review: true)
        }
        return Decision(accepted: false, reason: "剔除：未检测到可用人脸", code: "undetected")
    }

    let lumaInfo = lumaPixels(in: cgImage)

    let qualityMap: [UUID: Float] = {
        guard config.minFaceQuality > 0 else { return [:] }
        var faceBoxes = [UUID: CGRect]()
        for face in faceObservations {
            faceBoxes[face.uuid] = visionFaceBox(face, imageWidth: cgImage.width, imageHeight: cgImage.height)
        }
        return visionQualityMap(cgImage: cgImage, faceBoxes: faceBoxes)
    }()

    let sorted = faceObservations.sorted {
        ($0.boundingBox.width * $0.boundingBox.height) > ($1.boundingBox.width * $1.boundingBox.height)
    }

    var checkedFaces = 0
    var rejectionHints = [String]()
    var borderlineBlink: Decision?
    var closedEyeDrop: Decision?

    for face in sorted.prefix(config.maxFacesToCheck) {
        checkedFaces += 1

        let box = visionFaceBox(face, imageWidth: cgImage.width, imageHeight: cgImage.height)
        if let brightness = faceBrightness(in: cgImage, faceBox: box),
           brightness.mean < config.minFaceLuma,
           brightness.brightRatio < config.minFaceBrightPixelRatio {
            rejectionHints.append(String(format: "人脸欠曝 mean=%.3f bright=%.3f", brightness.mean, brightness.brightRatio))
            continue
        }

        if config.minFaceQuality > 0 {
            if let qualityScore = qualityMap[face.uuid] {
                let quality = Double(qualityScore)
                if quality < config.minFaceQuality {
                    rejectionHints.append(String(format: "人脸质量低 quality=%.3f", quality))
                    continue
                }
            }
        }

        let faceSharpness: Double? = {
            guard let lumaInfo else { return nil }
            return laplacianSharpness(
                luma: lumaInfo.pixels,
                width: lumaInfo.width,
                height: lumaInfo.height,
                rect: box
            )
        }()

        var eyeLandmarksAvailable = false
        if let landmarks = face.landmarks {
            let leftEyePoints = landmarkPoints(landmarks.leftEye)
            let rightEyePoints = landmarkPoints(landmarks.rightEye)

            if leftEyePoints.count >= 6 && rightEyePoints.count >= 6 {
                eyeLandmarksAvailable = true
                cacheAlignedEyeCropsIfNeeded(
                    cgImage: cgImage,
                    face: face,
                    leftEyePoints: leftEyePoints,
                    rightEyePoints: rightEyePoints,
                    sourceURL: sourceURL,
                    config: config
                )
                let geometry = eyeGeometry(face: face, leftEyePoints: leftEyePoints, rightEyePoints: rightEyePoints)
                let avgEAR = geometry.averageEAR

                if avgEAR < config.closedEyeThreshold {
                    if geometry.poseRisk && avgEAR >= config.unambiguousClosedEyeThreshold {
                        let reason = String(
                            format: "保留但建议人工审查：眼睛疑似闭合但姿态/遮挡不适合自动剔除 EAR=%.3f（%@）",
                            avgEAR,
                            geometry.reason ?? "姿态不稳定"
                        )
                        return Decision(
                            accepted: true,
                            reason: reason,
                            code: "poseEyeReview",
                            review: true,
                            eyeAspectRatio: avgEAR,
                            faceSharpness: faceSharpness,
                            faceDetected: true
                        )
                    } else {
                        closedEyeDrop = Decision(
                            accepted: false,
                            reason: String(format: "剔除：明显闭眼/眨眼 EAR=%.3f (强闭眼阈值=%.3f)", avgEAR, config.closedEyeThreshold),
                            code: "closedEye",
                            eyeAspectRatio: avgEAR,
                            faceSharpness: faceSharpness,
                            faceDetected: true
                        )
                        rejectionHints.append(String(format: "明显闭眼 EAR=%.3f (阈值=%.3f)", avgEAR, config.closedEyeThreshold))
                    }
                    continue
                }

                let cropURLs = eyeCropURLs(
                    cgImage: cgImage,
                    face: face,
                    leftEyePoints: leftEyePoints,
                    rightEyePoints: rightEyePoints
                )
                defer {
                    for url in cropURLs {
                        try? FileManager.default.removeItem(at: url)
                    }
                }
                if config.eyeBackend == "legacy-openvino",
                   let score = openVINOEyeScore(cropURLs: cropURLs, config: config) {
                    if config.verbose {
                        let values = score.closed.map { String(format: "%.2f", $0) }.joined(separator: ",")
                        print(String(format: "OPENVINO %@ EAR=%.3f closed=[%@] avg=%.2f max=%.2f", sourceURL?.lastPathComponent ?? "-", avgEAR, values, score.averageClosed, score.maxClosed))
                    }
                    if let decision = openVINOEyeDecision(score: score, geometry: geometry, faceSharpness: faceSharpness, config: config) {
                        if decision.accepted {
                            return decision
                        }
                        closedEyeDrop = decision
                        rejectionHints.append(
                            String(format: "OpenVINO闭眼 closedAvg=%.2f closedMin=%.2f", score.averageClosed, score.minClosed)
                        )
                        continue
                    }
                }

                if avgEAR < config.earThreshold {
                    let hint = String(
                        format: "保留待比较：疑似眨眼 EAR=%.3f (比较阈值=%.3f)",
                        avgEAR,
                        config.earThreshold
                    )
                    borderlineBlink = Decision(
                        accepted: true,
                        reason: hint,
                        code: "maybeBlink",
                        review: true,
                        eyeAspectRatio: avgEAR,
                        faceSharpness: faceSharpness,
                        faceDetected: true
                    )
                    continue
                }

                if avgEAR < config.eyeReviewThreshold {
                    return Decision(
                        accepted: true,
                        reason: String(format: "保留但建议人工审查：眼睛状态偏弱 EAR=%.3f (复核阈值=%.3f)", avgEAR, config.eyeReviewThreshold),
                        code: "eyeReview",
                        review: true,
                        eyeAspectRatio: avgEAR,
                        faceSharpness: faceSharpness,
                        faceDetected: true
                    )
                }

                let eyeSharpness: Double? = {
                    guard let lumaInfo else { return nil }
                    let allEyePoints = (leftEyePoints + rightEyePoints).map {
                        imagePoint(from: $0, face: face, imageWidth: cgImage.width, imageHeight: cgImage.height)
                    }
                    guard let eyeRect = expandedRect(
                        containing: allEyePoints,
                        padding: 1.0,
                        limit: CGRect(x: 0, y: 0, width: cgImage.width, height: cgImage.height)
                    ) else {
                        return nil
                    }
                    return laplacianSharpness(
                        luma: lumaInfo.pixels,
                        width: lumaInfo.width,
                        height: lumaInfo.height,
                        rect: eyeRect
                    )
                }()

                let weakestSharpness = min(faceSharpness ?? Double.greatestFiniteMagnitude, eyeSharpness ?? Double.greatestFiniteMagnitude)
                if weakestSharpness < config.sharpnessReviewThreshold {
                    return Decision(
                        accepted: true,
                        reason: String(
                            format: "保留但建议人工审查：脸/眼区域偏软 faceSharp=%.1f eyeSharp=%.1f (复核阈值=%.1f)",
                            faceSharpness ?? -1,
                            eyeSharpness ?? -1,
                            config.sharpnessReviewThreshold
                        ),
                        code: "sharpnessReview",
                        review: true,
                        eyeAspectRatio: avgEAR,
                        faceSharpness: faceSharpness,
                        eyeSharpness: eyeSharpness,
                        faceDetected: true
                    )
                }
            }
        }

        if !eyeLandmarksAvailable {
            let cropURLs = heuristicEyeCropURLs(cgImage: cgImage, face: face)
            defer {
                for url in cropURLs {
                    try? FileManager.default.removeItem(at: url)
                }
            }
            if config.eyeBackend == "legacy-openvino",
               let score = openVINOEyeScore(cropURLs: cropURLs, config: config) {
                if config.verbose {
                    let values = score.closed.map { String(format: "%.2f", $0) }.joined(separator: ",")
                    print(String(format: "OPENVINO %@ heuristic closed=[%@] avg=%.2f max=%.2f", sourceURL?.lastPathComponent ?? "-", values, score.averageClosed, score.maxClosed))
                }
                if let decision = openVINOEyeDecision(score: score, geometry: nil, faceSharpness: faceSharpness, config: config) {
                    if decision.accepted {
                        return decision
                    }
                    closedEyeDrop = decision
                    rejectionHints.append(
                        String(format: "OpenVINO启发式闭眼 closedAvg=%.2f closedMin=%.2f", score.averageClosed, score.minClosed)
                    )
                    continue
                }
            }

            let faceArea = Double(face.boundingBox.width * face.boundingBox.height)
            if faceArea >= 0.012 {
                return Decision(
                    accepted: true,
                    reason: String(format: "保留但建议人工审查：检测到人脸但眼部关键点缺失 faceArea=%.3f", faceArea),
                    code: "eyeLandmarkReview",
                    review: true,
                    faceSharpness: faceSharpness,
                    faceDetected: true
                )
            }
        }

        if let reason = closeupReviewReason(face: face, config: config) {
            return Decision(
                accepted: true,
                reason: reason,
                code: "closeupReview",
                review: true,
                faceSharpness: faceSharpness,
                faceDetected: true
            )
        }

        return Decision(
            accepted: true,
            reason: "通过：\(checkedFaces) 张检测人脸中有可用脸",
            eyeAspectRatio: face.landmarks.flatMap { landmarks -> Double? in
                let leftEyePoints = landmarkPoints(landmarks.leftEye)
                let rightEyePoints = landmarkPoints(landmarks.rightEye)
                guard leftEyePoints.count >= 6 && rightEyePoints.count >= 6 else { return nil }
                return eyeGeometry(face: face, leftEyePoints: leftEyePoints, rightEyePoints: rightEyePoints).averageEAR
            },
            faceSharpness: faceSharpness,
            faceDetected: true
        )
    }

    if let closedEyeDrop {
        return closedEyeDrop
    }

    if let borderlineBlink {
        return borderlineBlink
    }

    if config.keepUndetected {
        return Decision(
            accepted: true,
            reason: "保留但建议人工审查：" + rejectionHints.joined(separator: "；"),
            code: "faceReview",
            review: true
        )
    }
    return Decision(accepted: false, reason: "剔除：" + rejectionHints.joined(separator: "；"))
}

func decideWithRotations(imageAt url: URL, cgImage: CGImage, config: Config) -> Decision {
    let originalDecision = detectFacesWithVision(cgImage: cgImage, sourceURL: url, config: config)
    if !originalDecision.reason.contains("未检测到可用人脸") && !originalDecision.reason.contains("Vision检测失败") {
        return originalDecision
    }

    for turns in [1, 3, 2] {
        guard let candidate = rotatedImage(cgImage, quarterTurns: turns) else { continue }
        let decision = detectFacesWithVision(cgImage: candidate, config: config)
        guard !decision.reason.contains("未检测到可用人脸"),
              !decision.reason.contains("Vision检测失败") else {
            continue
        }
        return Decision(
            accepted: decision.accepted,
            reason: "\(decision.reason) rotation=\(turns * 90)",
            code: decision.code,
            review: decision.review,
            eyeAspectRatio: decision.eyeAspectRatio,
            faceSharpness: decision.faceSharpness,
            eyeSharpness: decision.eyeSharpness,
            faceDetected: decision.faceDetected,
            finalScore: decision.finalScore
        )
    }

    if config.keepUndetected {
        return Decision(accepted: true, reason: "保留待比较：未检测到可用人脸", code: "undetected", review: true)
    }
    return originalDecision
}

func decide(imageAt url: URL, config: Config) -> Decision {
    guard let cgImage = imageThumbnail(from: url, maxPixels: config.thumbnailMaxPixels) else {
        return Decision(accepted: false, reason: "无法读取图片")
    }

    let faceDecision = decideWithRotations(imageAt: url, cgImage: cgImage, config: config)
    guard faceDecision.accepted else {
        return faceDecision
    }

    if let brightness = imageBrightness(in: cgImage) {
        if brightness.mean < config.minImageLuma && brightness.brightRatio < 0.02 {
            return Decision(
                accepted: false,
                reason: String(format: "剔除：整张照片严重欠曝 mean=%.3f bright=%.3f", brightness.mean, brightness.brightRatio)
            )
        }

        if brightness.mean > config.maxImageLuma && brightness.clippedRatio > 0.60 {
            return Decision(
                accepted: false,
                reason: String(format: "剔除：整张照片严重过曝 mean=%.3f clipped=%.3f", brightness.mean, brightness.clippedRatio)
            )
        }
    }

    return faceDecision
}

func imageFiles(in directory: URL, recursive: Bool) -> [URL] {
    let fm = FileManager.default
    let keys: [URLResourceKey] = [.isRegularFileKey, .isDirectoryKey, .nameKey]

    if recursive {
        guard let enumerator = fm.enumerator(at: directory, includingPropertiesForKeys: keys, options: [.skipsHiddenFiles]) else { return [] }
        return enumerator.compactMap { item in
            guard let url = item as? URL else { return nil }
            if url.pathComponents.contains("screened") || url.pathComponents.contains("JPEG_screened") {
                return nil
            }
            guard supportedExtensions.contains(url.pathExtension.lowercased()) else { return nil }
            return url
        }.sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
    }

    guard let urls = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: keys, options: [.skipsHiddenFiles]) else { return [] }
    return urls.filter { supportedExtensions.contains($0.pathExtension.lowercased()) }
        .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
}

func copyPreservingUniqueName(from source: URL, to outputDirectory: URL) throws {
    let fm = FileManager.default
    try fm.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

    let destination = outputDirectory.appendingPathComponent(source.lastPathComponent)
    if fm.fileExists(atPath: destination.path) {
        return
    }

    try fm.copyItem(at: source, to: destination)
}

func syncOutputDirectory(_ outputDirectory: URL, keeping acceptedBasenames: Set<String>, extensions: Set<String>) -> Int {
    let fm = FileManager.default
    guard let urls = try? fm.contentsOfDirectory(at: outputDirectory, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else {
        return 0
    }

    var removed = 0
    for url in urls {
        guard extensions.contains(url.pathExtension.lowercased()) else { continue }
        let basename = url.deletingPathExtension().lastPathComponent
        guard !acceptedBasenames.contains(basename) else { continue }
        do {
            try fm.removeItem(at: url)
            removed += 1
        } catch {
            print("ERROR remove stale output \(url.lastPathComponent): \(error.localizedDescription)")
        }
    }
    return removed
}

func syncOutputFiles(_ outputDirectory: URL, keeping filenames: Set<String>, extensions: Set<String>) -> Int {
    let fm = FileManager.default
    guard let urls = try? fm.contentsOfDirectory(at: outputDirectory, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else {
        return 0
    }

    var removed = 0
    for url in urls {
        guard extensions.contains(url.pathExtension.lowercased()) else { continue }
        guard !filenames.contains(url.lastPathComponent) else { continue }
        do {
            try fm.removeItem(at: url)
            removed += 1
        } catch {
            print("ERROR remove stale output \(url.lastPathComponent): \(error.localizedDescription)")
        }
    }
    return removed
}

func numericSuffix(_ value: String) -> Int? {
    var digits = ""
    for character in value.reversed() {
        if character.isNumber {
            digits.append(character)
        } else if !digits.isEmpty {
            break
        }
    }
    guard !digits.isEmpty else { return nil }
    return Int(String(digits.reversed()))
}

func isSameGroup(_ source: ScreeningRecord, _ candidate: ScreeningRecord, config: Config) -> Bool {
    let sourceNumber = numericSuffix(source.basename)
    let candidateNumber = numericSuffix(candidate.basename)

    if let sourceNumber, let candidateNumber {
        let distance = abs(candidateNumber - sourceNumber)
        if distance <= config.groupWindow {
            return true
        }
        guard distance <= config.visualGroupWindow else {
            return false
        }
    }

    if let sourceHash = source.perceptualHash,
       let candidateHash = candidate.perceptualHash,
       hammingDistance(sourceHash, candidateHash) <= config.similarityThreshold {
        return true
    }

    if let sourcePrint = source.featurePrint,
       let candidatePrint = candidate.featurePrint,
       let distance = featurePrintDistance(sourcePrint, candidatePrint),
       distance <= config.featurePrintDistanceThreshold {
        return true
    }

    return false
}

func hasNearbyGoodAlternative(for index: Int, in records: [ScreeningRecord], config: Config) -> Bool {
    let source = records[index]
    for candidateIndex in records.indices {
        guard candidateIndex != index else { continue }
        let candidate = records[candidateIndex]
        guard candidate.decision.accepted,
              candidate.decision.code == "keep" else {
            continue
        }

        if isSameGroup(source, candidate, config: config) {
            return true
        }
    }
    return false
}

func hasNearbySharperAlternative(for index: Int, in records: [ScreeningRecord], config: Config) -> Bool {
    let source = records[index]
    guard let sourceSharpness = source.decision.eyeSharpness ?? source.decision.faceSharpness else {
        return false
    }

    for candidateIndex in records.indices {
        guard candidateIndex != index else { continue }
        let candidate = records[candidateIndex]
        guard candidate.decision.accepted,
              candidate.decision.code == "keep",
              isSameGroup(source, candidate, config: config) else {
            continue
        }
        guard let candidateSharpness = candidate.decision.eyeSharpness ?? candidate.decision.faceSharpness else {
            continue
        }
        if candidateSharpness >= config.sharpnessReviewThreshold &&
            candidateSharpness >= sourceSharpness * 1.6 {
            return true
        }
    }
    return false
}

func applyRelativeCulling(records: [ScreeningRecord], config: Config) -> [ScreeningRecord] {
    var adjusted = records
    for index in adjusted.indices {
        let decision = adjusted[index].decision
        guard decision.accepted else { continue }

        switch decision.code {
        case "maybeBlink":
            guard config.autoDropEyeIssues else {
                continue
            }
            guard let ear = decision.eyeAspectRatio,
                  ear < config.relativeBlinkDropThreshold,
                  hasNearbyGoodAlternative(for: index, in: adjusted, config: config) else {
                continue
            }
            adjusted[index].decision = Decision(
                accepted: false,
                reason: String(format: "剔除：疑似眨眼且同组有更好替代 EAR=%.3f", ear),
                code: "relativeBlink",
                eyeAspectRatio: ear,
                faceDetected: true
            )
        case "undetected":
            guard config.autoDropEyeIssues else {
                continue
            }
            guard hasNearbyGoodAlternative(for: index, in: adjusted, config: config) else {
                continue
            }
            adjusted[index].decision = Decision(
                accepted: false,
                reason: "剔除：未检测到可用人脸且同组有更好替代",
                code: "relativeUndetected"
            )
        case "sharpnessReview":
            guard config.autoDropEyeIssues else {
                continue
            }
            guard let sharpness = decision.eyeSharpness ?? decision.faceSharpness,
                  sharpness < config.sharpnessDropThreshold,
                  hasNearbySharperAlternative(for: index, in: adjusted, config: config) else {
                continue
            }
            adjusted[index].decision = Decision(
                accepted: false,
                reason: String(format: "剔除：脸/眼区域明显偏软且同组有更清楚替代 sharp=%.1f", sharpness),
                code: "relativeSoft",
                eyeAspectRatio: decision.eyeAspectRatio,
                faceSharpness: decision.faceSharpness,
                eyeSharpness: decision.eyeSharpness,
                faceDetected: true
            )
        default:
            continue
        }
    }
    return adjusted
}

func decisionReplacing(
    _ decision: Decision,
    accepted: Bool? = nil,
    reason: String? = nil,
    code: String? = nil,
    review: Bool? = nil,
    finalScore: Double? = nil
) -> Decision {
    Decision(
        accepted: accepted ?? decision.accepted,
        reason: reason ?? decision.reason,
        code: code ?? decision.code,
        review: review ?? decision.review,
        eyeAspectRatio: decision.eyeAspectRatio,
        faceSharpness: decision.faceSharpness,
        eyeSharpness: decision.eyeSharpness,
        faceDetected: decision.faceDetected,
        finalScore: finalScore ?? decision.finalScore
    )
}

func eyeStateFeatures(for index: Int, scores: [String: EyeBackendScore]) -> EyeStateFeatures? {
    let left = scores["\(index):left"]
    let right = scores["\(index):right"]
    guard left != nil || right != nil else { return nil }

    let leftOpen = left?.openProb ?? left?.closedProb.map { 1.0 - $0 }
    let rightOpen = right?.openProb ?? right?.closedProb.map { 1.0 - $0 }
    let leftClosed = left?.closedProb ?? leftOpen.map { 1.0 - $0 }
    let rightClosed = right?.closedProb ?? rightOpen.map { 1.0 - $0 }
    let validCount = [left, right].filter { ($0?.validCrop ?? false) }.count
    let visibleValues = [left?.visibleProb, right?.visibleProb].compactMap { $0 }
    let openValues = [leftOpen, rightOpen].compactMap { $0 }
    let confidence = openValues.map { abs($0 - 0.5) * 2.0 }.min()
    let conflict: Double? = {
        guard let leftOpen, let rightOpen else { return nil }
        return abs(leftOpen - rightOpen)
    }()

    var notes = [String]()
    if validCount == 1 {
        notes.append("only_one_eye_valid")
    }
    if validCount == 0 {
        notes.append("invalid_eye_crops")
    }
    if let conflict, conflict >= 0.35 {
        notes.append("left_right_conflict")
    }
    if let confidence, confidence < 0.24 {
        notes.append("low_model_confidence")
    }
    if visibleValues.contains(where: { $0 < 0.50 }) {
        notes.append("low_eye_visibility")
    }

    return EyeStateFeatures(
        leftOpenProb: leftOpen,
        rightOpenProb: rightOpen,
        leftClosedProb: leftClosed,
        rightClosedProb: rightClosed,
        leftVisibleProb: left?.visibleProb,
        rightVisibleProb: right?.visibleProb,
        leftValidCrop: left?.validCrop ?? false,
        rightValidCrop: right?.validCrop ?? false,
        modelBackend: left?.backend ?? right?.backend,
        confidence: confidence,
        conflict: conflict,
        validEyeCount: validCount,
        notes: notes
    )
}

func finalEyeScore(decision: Decision, eyeState: EyeStateFeatures?) -> Double {
    var score = 0.72
    if let ear = decision.eyeAspectRatio {
        score += min(0.18, max(-0.28, (ear - 0.20) * 1.25))
    }
    if let eyeState {
        let openValues = [eyeState.leftOpenProb, eyeState.rightOpenProb].compactMap { $0 }
        if !openValues.isEmpty {
            score = (score * 0.45) + ((openValues.reduce(0, +) / Double(openValues.count)) * 0.55)
        }
        if eyeState.validEyeCount == 1 {
            score -= 0.08
        }
        if eyeState.validEyeCount == 0 {
            score -= 0.16
        }
        if let conflict = eyeState.conflict {
            score -= min(0.16, conflict * 0.20)
        }
        if let confidence = eyeState.confidence, confidence < 0.24 {
            score -= 0.08
        }
    }
    if decision.code == "poseEyeReview" || decision.reason.contains("侧脸") || decision.reason.contains("低头") {
        score += 0.05
    }
    return min(1.0, max(0.0, score))
}

func applyEyeStateFusion(records: [ScreeningRecord], scores: [String: EyeBackendScore], config: Config) -> [ScreeningRecord] {
    var adjusted = records
    let reviewClosedThreshold: Double
    let dropClosedThreshold: Double
    switch config.reviewPolicy {
    case "conservative":
        reviewClosedThreshold = 0.74
        dropClosedThreshold = 0.94
    case "strict":
        reviewClosedThreshold = 0.60
        dropClosedThreshold = 0.86
    default:
        reviewClosedThreshold = 0.68
        dropClosedThreshold = 0.90
    }
    for index in adjusted.indices {
        let features = eyeStateFeatures(for: index, scores: scores)
        adjusted[index].eyeState = features
        let old = adjusted[index].decision
        let finalScore = finalEyeScore(decision: old, eyeState: features)
        var reasonParts = [String(format: "final=%.2f", finalScore)]
        if let features {
            if let left = features.leftOpenProb {
                reasonParts.append(String(format: "Lopen=%.2f", left))
            }
            if let right = features.rightOpenProb {
                reasonParts.append(String(format: "Ropen=%.2f", right))
            }
            if !features.notes.isEmpty {
                reasonParts.append(features.notes.joined(separator: ","))
            }
        }

        guard let features else {
            adjusted[index].decision = decisionReplacing(old, finalScore: finalScore)
            continue
        }

        if !old.accepted {
            adjusted[index].decision = decisionReplacing(old, finalScore: finalScore)
            continue
        }

        let closedValues = [features.leftClosedProb, features.rightClosedProb].compactMap { $0 }
        let minClosed = closedValues.min() ?? 0
        let avgClosed = closedValues.isEmpty ? 0 : closedValues.reduce(0, +) / Double(closedValues.count)
        let poseOrOcclusionRisk = old.code == "poseEyeReview" ||
            old.reason.contains("侧脸") ||
            old.reason.contains("低头") ||
            features.validEyeCount < 2 ||
            features.notes.contains("left_right_conflict") ||
            features.notes.contains("low_eye_visibility")

        if features.validEyeCount == 2,
           minClosed >= dropClosedThreshold - 0.02,
           avgClosed >= dropClosedThreshold,
           !poseOrOcclusionRisk {
            adjusted[index].decision = Decision(
                accepted: false,
                reason: "剔除：批量眼睛模型判断双眼高概率闭合（\(reasonParts.joined(separator: "；"))）",
                code: "eyeModelClosed",
                eyeAspectRatio: old.eyeAspectRatio,
                faceSharpness: old.faceSharpness,
                eyeSharpness: old.eyeSharpness,
                faceDetected: old.faceDetected,
                finalScore: finalScore
            )
            continue
        }

        if avgClosed >= reviewClosedThreshold ||
            minClosed >= 0.74 ||
            finalScore < 0.42 ||
            poseOrOcclusionRisk && avgClosed >= 0.52 {
            adjusted[index].decision = Decision(
                accepted: true,
                reason: "保留但建议人工审查：眼睛模型/姿态融合后不确定（\(reasonParts.joined(separator: "；"))）",
                code: "eyeModelReview",
                review: true,
                eyeAspectRatio: old.eyeAspectRatio,
                faceSharpness: old.faceSharpness,
                eyeSharpness: old.eyeSharpness,
                faceDetected: old.faceDetected,
                finalScore: finalScore
            )
            continue
        }

        adjusted[index].decision = decisionReplacing(old, finalScore: finalScore)
    }
    return adjusted
}

func reviewRecords(_ records: [ScreeningRecord]) -> [ScreeningRecord] {
    records.filter {
        $0.decision.accepted && $0.decision.review
    }
}

func median(_ values: [Double]) -> Double? {
    guard !values.isEmpty else { return nil }
    let sorted = values.sorted()
    let middle = sorted.count / 2
    if sorted.count % 2 == 0 {
        return (sorted[middle - 1] + sorted[middle]) / 2.0
    }
    return sorted[middle]
}

func qualityScore(for record: ScreeningRecord) -> Double {
    var score = record.decision.finalScore ?? finalEyeScore(decision: record.decision, eyeState: record.eyeState)
    if let sharpness = record.decision.eyeSharpness ?? record.decision.faceSharpness {
        score += min(0.18, max(0.0, sharpness / 220.0))
    }
    if !record.decision.accepted {
        score -= 0.25
    }
    if record.decision.review {
        score -= 0.08
    }
    return score
}

func applyBurstGrouping(records: [ScreeningRecord], config: Config) -> [ScreeningRecord] {
    guard config.enableBurstGrouping, records.count > 1 else { return records }
    var adjusted = records
    var visited = Set<Int>()
    var groupNumber = 1

    for index in adjusted.indices {
        guard !visited.contains(index) else { continue }
        var group = [index]
        visited.insert(index)
        for other in adjusted.indices where !visited.contains(other) {
            if isSameGroup(adjusted[index], adjusted[other], config: config) {
                group.append(other)
                visited.insert(other)
            }
        }

        let ranked = group.sorted {
            let left = qualityScore(for: adjusted[$0])
            let right = qualityScore(for: adjusted[$1])
            if left == right {
                return adjusted[$0].filename.localizedStandardCompare(adjusted[$1].filename) == .orderedAscending
            }
            return left > right
        }
        let bestScore = ranked.first.map { qualityScore(for: adjusted[$0]) } ?? 0
        let groupID = String(format: "G%04d", groupNumber)
        groupNumber += 1

        for (rankIndex, recordIndex) in ranked.enumerated() {
            let score = qualityScore(for: adjusted[recordIndex])
            adjusted[recordIndex].burst = BurstInfo(
                groupID: groupID,
                rank: rankIndex + 1,
                groupSize: group.count,
                isBestCandidate: rankIndex == 0,
                relativeScore: score - bestScore
            )
        }
    }

    return adjusted
}

func applyBurstRelativeDecisions(records: [ScreeningRecord], config: Config) -> [ScreeningRecord] {
    guard config.enableBurstGrouping else { return records }
    var adjusted = records
    for index in adjusted.indices {
        let record = adjusted[index]
        guard let burst = record.burst, burst.groupSize > 1 else { continue }
        let score = record.decision.finalScore ?? qualityScore(for: record)
        guard burst.relativeScore < -0.22 || score < 0.42 else { continue }

        if !record.decision.accepted {
            continue
        }
        let old = record.decision
        let reason = String(
            format: "保留但建议人工审查：同组相似照片中眼睛/清晰度排名靠后 group=%@ rank=%d/%d rel=%.2f；%@",
            burst.groupID,
            burst.rank,
            burst.groupSize,
            burst.relativeScore,
            old.reason
        )
        adjusted[index].decision = decisionReplacing(
            old,
            reason: reason,
            code: "burstReview",
            review: true,
            finalScore: score
        )
    }
    return adjusted
}

func csvFields(_ line: String) -> [String] {
    var fields = [String]()
    var current = ""
    var inQuotes = false
    var iterator = line.makeIterator()
    while let char = iterator.next() {
        if char == "\"" {
            if inQuotes, let next = iterator.next() {
                if next == "\"" {
                    current.append("\"")
                } else {
                    inQuotes = false
                    current.append(next)
                }
            } else {
                inQuotes.toggle()
            }
        } else if char == "," && !inQuotes {
            fields.append(current)
            current = ""
        } else {
            current.append(char)
        }
    }
    fields.append(current)
    return fields
}

func feedbackCSVText(from url: URL?, config: Config) -> String? {
    guard let url,
          FileManager.default.fileExists(atPath: url.path) else {
        return nil
    }

    if url.pathExtension.lowercased() != "xlsx" {
        return try? String(contentsOf: url, encoding: .utf8)
    }

    guard let converter = config.labelsConverterScript,
          FileManager.default.fileExists(atPath: converter.path) else {
        if config.verbose {
            print("FEEDBACK xlsx converter missing: \(config.labelsConverterScript?.path ?? "-")")
        }
        return nil
    }

    let pythonCandidates = [
        config.openVINOPython?.path,
        "/Users/tan/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3",
        "/usr/bin/python3"
    ].compactMap { $0 }
    guard let python = pythonCandidates.first(where: { FileManager.default.fileExists(atPath: $0) }) else {
        return nil
    }

    let process = Process()
    process.executableURL = URL(fileURLWithPath: python)
    process.arguments = [converter.path, url.path]
    let stdout = Pipe()
    let stderr = Pipe()
    process.standardOutput = stdout
    process.standardError = stderr
    do {
        try process.run()
        process.waitUntilExit()
    } catch {
        if config.verbose {
            print("FEEDBACK xlsx converter failed: \(error.localizedDescription)")
        }
        return nil
    }
    guard process.terminationStatus == 0 else {
        if config.verbose {
            let data = stderr.fileHandleForReading.readDataToEndOfFile()
            print("FEEDBACK xlsx converter exited \(process.terminationStatus): \(String(data: data, encoding: .utf8) ?? "")")
        }
        return nil
    }
    let data = stdout.fileHandleForReading.readDataToEndOfFile()
    return String(data: data, encoding: .utf8)
}

func parseFeedbackRows(text: String) -> [FeedbackRow] {
    let lines = text.split(whereSeparator: \.isNewline).map(String.init)
    guard let header = lines.first else { return [] }
    let headers = csvFields(header)
    let index = Dictionary(uniqueKeysWithValues: headers.enumerated().map { ($0.element, $0.offset) })
    return lines.dropFirst().compactMap { line in
        let fields = csvFields(line)
        func value(_ key: String) -> String? {
            guard let idx = index[key], fields.indices.contains(idx), !fields[idx].isEmpty else { return nil }
            return fields[idx]
        }
        guard let imagePath = value("image_path") else {
            return nil
        }
        let label = value("human_label")?.lowercased()
        let basename = URL(fileURLWithPath: imagePath).deletingPathExtension().lastPathComponent
        return FeedbackRow(
            imagePath: imagePath,
            basename: basename,
            groupID: value("group_id"),
            autoDecision: value("auto_decision"),
            humanLabel: ["keep", "drop", "review"].contains(label ?? "") ? label : nil,
            humanReason: value("human_reason"),
            finalScore: value("final_score").flatMap(Double.init)
        )
    }
}

func loadFeedbackRows(config: Config) -> [FeedbackRow] {
    let sourceURLs = [config.preferencesCSV, config.feedbackCSV].compactMap { $0 }
    var rows = [FeedbackRow]()
    for sourceURL in sourceURLs {
        guard let text = feedbackCSVText(from: sourceURL, config: config) else {
            continue
        }
        rows.append(contentsOf: parseFeedbackRows(text: text))
    }
    return rows
}

func loadCurrentFeedbackRows(config: Config) -> [FeedbackRow] {
    guard let text = feedbackCSVText(from: config.feedbackCSV, config: config) else {
        return []
    }
    return parseFeedbackRows(text: text)
}

func appendLearnedPreferences(config: Config) {
    guard let learnURL = config.learnFromLabels,
          let preferencesURL = config.preferencesCSV,
          let text = feedbackCSVText(from: learnURL, config: config) else {
        return
    }
    let learnedRows = parseFeedbackRows(text: text).filter { $0.humanLabel != nil }
    guard !learnedRows.isEmpty else {
        print("[PREFERENCES] no human labels found in \(learnURL.path)")
        return
    }

    let header = "image_path,group_id,auto_decision,human_label,human_reason,left_open_prob,right_open_prob,left_visible_prob,right_visible_prob,final_score,updated_at"
    var existingKeys = Set<String>()
    if let existing = try? String(contentsOf: preferencesURL, encoding: .utf8) {
        for row in parseFeedbackRows(text: existing) where row.humanLabel != nil {
            existingKeys.insert("\(row.basename)|\(row.humanLabel ?? "")|\(row.humanReason ?? "")")
        }
    }

    var linesToAppend = [String]()
    for row in learnedRows {
        let key = "\(row.basename)|\(row.humanLabel ?? "")|\(row.humanReason ?? "")"
        guard !existingKeys.contains(key) else { continue }
        let values = [
            row.imagePath,
            row.groupID ?? "",
            row.autoDecision ?? "",
            row.humanLabel ?? "",
            row.humanReason ?? "",
            "",
            "",
            "",
            "",
            row.finalScore.map { String(format: "%.4f", $0) } ?? "",
            isoTimestamp()
        ]
        let line = values.map(csvEscaped).joined(separator: ",")
        linesToAppend.append(line)
        existingKeys.insert(key)
    }

    do {
        try FileManager.default.createDirectory(at: preferencesURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let fileExists = FileManager.default.fileExists(atPath: preferencesURL.path)
        if !fileExists {
            try (header + "\n").write(to: preferencesURL, atomically: true, encoding: .utf8)
        }
        if !linesToAppend.isEmpty {
            let handle = try FileHandle(forWritingTo: preferencesURL)
            defer { try? handle.close() }
            try handle.seekToEnd()
            if let data = (linesToAppend.joined(separator: "\n") + "\n").data(using: .utf8) {
                try handle.write(contentsOf: data)
            }
        }
        print("[PREFERENCES] learned=\(linesToAppend.count) total_input_labels=\(learnedRows.count) output: \(preferencesURL.path)")
    } catch {
        print("ERROR preferences \(preferencesURL.path): \(error.localizedDescription)")
    }
}

func feedbackRowsByBasename(config: Config) -> [String: FeedbackRow] {
    var result = [String: FeedbackRow]()
    for row in loadCurrentFeedbackRows(config: config) where row.humanLabel != nil {
        result[row.basename] = row
    }
    return result
}

func loadFeedbackScores(config: Config) -> [(label: String, finalScore: Double)] {
    loadFeedbackRows(config: config).compactMap { row in
        guard let label = row.humanLabel,
              let score = row.finalScore else {
            return nil
        }
        return (label, score)
    }
}

func applyBaseFinalScores(records: [ScreeningRecord]) -> [ScreeningRecord] {
    records.map { record in
        var adjusted = record
        if adjusted.decision.finalScore == nil {
            let score = finalEyeScore(decision: adjusted.decision, eyeState: adjusted.eyeState)
            adjusted.decision = decisionReplacing(adjusted.decision, finalScore: score)
        }
        return adjusted
    }
}

func applyFeedbackOverrides(records: [ScreeningRecord], config: Config) -> [ScreeningRecord] {
    let rowsByBasename = feedbackRowsByBasename(config: config)
    guard !rowsByBasename.isEmpty else { return records }
    var adjusted = records
    for index in adjusted.indices {
        guard let row = rowsByBasename[adjusted[index].basename],
              let label = row.humanLabel else {
            continue
        }
        let old = adjusted[index].decision
        let reasonSuffix = row.humanReason.map { "；人工理由：\($0)" } ?? ""
        switch label {
        case "keep":
            adjusted[index].decision = Decision(
                accepted: true,
                reason: "通过：labels人工标注为keep\(reasonSuffix)",
                code: "feedbackKeep",
                review: false,
                eyeAspectRatio: old.eyeAspectRatio,
                faceSharpness: old.faceSharpness,
                eyeSharpness: old.eyeSharpness,
                faceDetected: old.faceDetected,
                finalScore: max(old.finalScore ?? finalEyeScore(decision: old, eyeState: adjusted[index].eyeState), 0.76)
            )
        case "drop":
            adjusted[index].decision = Decision(
                accepted: false,
                reason: "剔除：labels人工标注为drop\(reasonSuffix)",
                code: "feedbackDropExact",
                review: false,
                eyeAspectRatio: old.eyeAspectRatio,
                faceSharpness: old.faceSharpness,
                eyeSharpness: old.eyeSharpness,
                faceDetected: old.faceDetected,
                finalScore: min(old.finalScore ?? finalEyeScore(decision: old, eyeState: adjusted[index].eyeState), 0.24)
            )
        case "review":
            adjusted[index].decision = Decision(
                accepted: true,
                reason: "保留但建议人工审查：labels人工标注为review\(reasonSuffix)",
                code: "feedbackReviewExact",
                review: true,
                eyeAspectRatio: old.eyeAspectRatio,
                faceSharpness: old.faceSharpness,
                eyeSharpness: old.eyeSharpness,
                faceDetected: old.faceDetected,
                finalScore: old.finalScore ?? finalEyeScore(decision: old, eyeState: adjusted[index].eyeState)
            )
        default:
            continue
        }
    }
    return adjusted
}

func applyFeedbackCalibration(records: [ScreeningRecord], config: Config) -> [ScreeningRecord] {
    let labeled = loadFeedbackScores(config: config)
    guard labeled.count >= 8 else { return records }

    let dropScores = labeled.filter { $0.label == "drop" }.map { $0.finalScore }
    let keepScores = labeled.filter { $0.label == "keep" }.map { $0.finalScore }
    guard let dropMedian = median(dropScores),
          let keepMedian = median(keepScores),
          keepMedian > dropMedian else {
        return records
    }

    let dropCutoff = min(0.35, (dropMedian * 0.70) + (keepMedian * 0.30))
    let reviewCutoff = min(0.55, (dropMedian * 0.30) + (keepMedian * 0.70))
    var adjusted = records
    for index in adjusted.indices {
        let old = adjusted[index].decision
        let score = old.finalScore ?? qualityScore(for: adjusted[index])
        if score <= dropCutoff,
           old.accepted,
           old.review,
           old.code != "poseEyeReview",
           !(adjusted[index].eyeState?.notes.contains("only_one_eye_valid") ?? false) {
            adjusted[index].decision = Decision(
                accepted: false,
                reason: String(format: "剔除：labels.csv轻量校准后判为低分样本 final=%.2f cutoff=%.2f；%@", score, dropCutoff, old.reason),
                code: "feedbackDrop",
                eyeAspectRatio: old.eyeAspectRatio,
                faceSharpness: old.faceSharpness,
                eyeSharpness: old.eyeSharpness,
                faceDetected: old.faceDetected,
                finalScore: score
            )
        } else if score < reviewCutoff, old.accepted, !old.review {
            adjusted[index].decision = decisionReplacing(
                old,
                reason: String(format: "保留但建议人工审查：labels.csv轻量校准后落入不确定区 final=%.2f", score),
                code: "feedbackReview",
                review: true,
                finalScore: score
            )
        }
    }
    return adjusted
}

func reviewBudget(totalCount: Int, candidateCount: Int, config: Config) -> Int {
    guard candidateCount > 0 else { return 0 }
    let ratioBudget = Int(ceil(Double(totalCount) * max(0.0, config.maxReviewRatio)))
    let bounded = min(config.maxReviewCount, max(config.minReviewCount, ratioBudget))
    return min(candidateCount, bounded)
}

func reviewPriority(record: ScreeningRecord, baselineEAR: Double?) -> Double {
    let decision = record.decision
    var priority = 0.0

    if let ear = decision.eyeAspectRatio {
        let baseline = baselineEAR ?? 0.30
        priority += max(0.0, baseline - ear) * 100.0
        priority += max(0.0, 0.28 - ear) * 45.0
        if ear < 0.20 {
            priority += 5.0
        }
        if ear < 0.18 {
            priority += 5.0
        }
    }

    switch decision.code {
    case "openVINOEyeReview":
        priority += 4.0
    case "maybeBlink":
        priority += 3.0
    case "eyeReview":
        priority += 2.5
    case "poseEyeReview":
        priority += 2.0
    case "eyeLandmarkReview":
        priority += 1.4
    case "undetected":
        priority += 1.0
    case "sharpnessReview":
        priority += 0.8
    default:
        if decision.reason.contains("rotation=") {
            priority += 0.6
        }
    }

    return priority
}

func keepDecision(from decision: Decision, reason: String) -> Decision {
    Decision(
        accepted: true,
        reason: reason,
        code: "keep",
        review: false,
        eyeAspectRatio: decision.eyeAspectRatio,
        faceSharpness: decision.faceSharpness,
        eyeSharpness: decision.eyeSharpness,
        faceDetected: decision.faceDetected,
        finalScore: decision.finalScore
    )
}

func applyAdaptiveReview(records: [ScreeningRecord], config: Config) -> [ScreeningRecord] {
    guard config.adaptiveReview else { return records }

    let candidates = records.enumerated().filter { _, record in
        record.decision.accepted && record.decision.review
    }
    let budget = reviewBudget(totalCount: records.count, candidateCount: candidates.count, config: config)
    guard candidates.count > budget else { return records }

    let baselineEAR = median(
        records.compactMap { record in
            guard record.decision.accepted,
                  record.decision.code == "keep",
                  let ear = record.decision.eyeAspectRatio,
                  ear > 0.18,
                  ear < 0.60 else {
                return nil
            }
            return ear
        }
    ) ?? median(
        records.compactMap { record in
            guard record.decision.accepted,
                  let ear = record.decision.eyeAspectRatio,
                  ear > 0.18,
                  ear < 0.60 else {
                return nil
            }
            return ear
        }
    )

    let selected = Set(
        candidates
            .sorted {
                let leftPriority = reviewPriority(record: $0.element, baselineEAR: baselineEAR)
                let rightPriority = reviewPriority(record: $1.element, baselineEAR: baselineEAR)
                if leftPriority == rightPriority {
                    return $0.element.filename.localizedStandardCompare($1.element.filename) == .orderedAscending
                }
                return leftPriority > rightPriority
            }
            .prefix(budget)
            .map { $0.offset }
    )

    var adjusted = records
    for candidate in candidates where !selected.contains(candidate.offset) {
        let oldDecision = adjusted[candidate.offset].decision
        let reason = String(
            format: "通过：自适应复核预算收敛后保留（原判断：%@）",
            oldDecision.reason
        )
        adjusted[candidate.offset].decision = keepDecision(from: oldDecision, reason: reason)
    }

    return adjusted
}

@discardableResult
func process(label: String, input: URL, output: URL, recursive: Bool, config: Config) -> ProcessResult {
    let files = imageFiles(in: input, recursive: recursive)
    var accepted = 0
    var rejected = 0
    var errors = 0
    var acceptedBasenames = Set<String>()
    var records = [ScreeningRecord]()
    var acceptedFiles = [URL]()
    var attentionFiles = [URL]()
    var keepFilenames = Set<String>()
    var attentionFilenames = Set<String>()
    var staleRemoved = 0
    var staleAttentionRemoved = 0

    print("\n[\(label)] \(files.count) files")
    for (fileIndex, file) in files.enumerated() {
        if config.verbose {
            print("[\(label)] analyzing \(fileIndex + 1)/\(files.count) \(file.lastPathComponent)")
        }
        let decision = decide(imageAt: file, config: config)
        let basename = file.deletingPathExtension().lastPathComponent
        let hash = autoreleasepool {
            perceptualHash(from: file)
        }
        records.append(
            ScreeningRecord(
                basename: basename,
                filename: file.lastPathComponent,
                url: file,
                perceptualHash: hash,
                featurePrint: nil,
                decision: decision,
                eyeState: nil,
                burst: nil
            )
        )
    }

    var cropEntries = [EyeCropEntry]()
    if config.useOpenVINOEyes && config.eyeBackend != "none" {
        for index in records.indices {
            if !records[index].decision.faceDetected && records[index].decision.code == "undetected" {
                continue
            }
            cropEntries.append(contentsOf: cachedEyeCropEntries(for: records[index], recordIndex: index))
        }
        if config.verbose {
            print("[EYES] reused cached aligned eye crops=\(cropEntries.count)")
        }
        let eyeScores = runBatchEyeBackend(entries: cropEntries, config: config)
        if config.verbose {
            print("[EYES] scored eye crops=\(eyeScores.count)")
        }
        records = applyEyeStateFusion(records: records, scores: eyeScores, config: config)
        if config.dumpEyeCrops == nil {
            for entry in cropEntries {
                try? FileManager.default.removeItem(at: entry.url)
            }
        }
        cachedAlignedEyeCropsByPath.removeAll(keepingCapacity: true)
    }
    records = applyBaseFinalScores(records: records)

    records = records.map { record in
        let printObservation = autoreleasepool {
            featurePrint(from: record.url)
        }
        return ScreeningRecord(
            basename: record.basename,
            filename: record.filename,
            url: record.url,
            perceptualHash: record.perceptualHash,
            featurePrint: printObservation,
            decision: record.decision,
            eyeState: record.eyeState,
            burst: record.burst
        )
    }

    records = applyBurstGrouping(records: records, config: config)
    records = applyBurstRelativeDecisions(records: records, config: config)
    records = applyFeedbackCalibration(records: records, config: config)
    records = applyRelativeCulling(records: records, config: config)
    records = applyAdaptiveReview(records: records, config: config)
    records = applyFeedbackOverrides(records: records, config: config)
    let reviewBasenames = Set(reviewRecords(records).map { $0.basename })

    for record in records {
        if record.decision.accepted {
            if reviewBasenames.contains(record.basename) {
                attentionFiles.append(record.url)
                attentionFilenames.insert(record.filename)
            } else {
                accepted += 1
                acceptedBasenames.insert(record.basename)
                acceptedFiles.append(record.url)
                keepFilenames.insert(record.filename)
            }
        } else {
            rejected += 1
            attentionFiles.append(record.url)
            attentionFilenames.insert(record.filename)
        }

        if config.verbose {
            print("\(record.decision.accepted ? "KEEP" : "DROP") \(record.filename) - \(record.decision.reason)")
        }
    }

    if !config.dryRun {
        for file in acceptedFiles {
            do {
                try copyPreservingUniqueName(from: file, to: output)
            } catch {
                errors += 1
                print("ERROR copy \(file.lastPathComponent): \(error.localizedDescription)")
            }
        }
        if let dropReviewOutput = config.jpegDropReviewOutput {
            for file in attentionFiles {
                do {
                    try copyPreservingUniqueName(from: file, to: dropReviewOutput)
                } catch {
                    errors += 1
                    print("ERROR copy drop/review \(file.lastPathComponent): \(error.localizedDescription)")
                }
            }
        }
    }

    if !config.dryRun && errors == 0 {
        staleRemoved = syncOutputFiles(output, keeping: keepFilenames, extensions: jpegExtensions)
        if let dropReviewOutput = config.jpegDropReviewOutput {
            staleAttentionRemoved = syncOutputFiles(
                dropReviewOutput,
                keeping: attentionFilenames,
                extensions: jpegExtensions
            )
        }
    }

    print("[\(label)] accepted=\(accepted) rejected=\(rejected) copyErrors=\(errors)")
    if staleRemoved > 0 {
        print("[\(label)] removed stale output files=\(staleRemoved)")
    }
    if staleAttentionRemoved > 0 {
        print("[\(label)] removed stale drop/review files=\(staleAttentionRemoved)")
    }
    if config.dryRun {
        print("[\(label)] dry-run only, no files copied")
    } else {
        print("[\(label)] output: \(output.path)")
        if let dropReviewOutput = config.jpegDropReviewOutput {
            print("[\(label)] drop/review output: \(dropReviewOutput.path)")
        }
    }
    return ProcessResult(acceptedBasenames: acceptedBasenames, records: records)
}

func markdownEscaped(_ value: String) -> String {
    value.replacingOccurrences(of: "|", with: "\\|")
}

func reportURL(config: Config) -> URL? {
    if let reportOutput = config.reportOutput {
        return reportOutput
    }
    guard !config.dryRun, let metadataOutput = config.metadataOutput else {
        return nil
    }
    return metadataOutput.appendingPathComponent("screen_report.md")
}

func reportURLs(config: Config) -> [URL] {
    if config.dryRun {
        guard let explicitReport = config.reportOutput else { return [] }
        return [explicitReport]
    }

    guard let primary = reportURL(config: config) else { return [] }
    return [primary]
}

func writeReport(records: [ScreeningRecord], rawCopied: Set<String>, config: Config) {
    let accepted = records.filter { $0.decision.accepted }
    let rejected = records.filter { !$0.decision.accepted }
    let needsReview = reviewRecords(records)

    print("\n[REPORT] must-drop photo IDs")
    print("| # | ID | Decision | Reason |")
    print("|---:|---|---|---|")
    for (index, record) in rejected.enumerated() {
        print("| \(index + 1) | \(record.basename) | DROP | \(record.decision.reason) |")
    }
    if rejected.isEmpty {
        print("| - | - | - | No must-drop photos |")
    }

    print("\n[REPORT] kept but needs manual review")
    print("| # | ID | Decision | Reason |")
    print("|---:|---|---|---|")
    for (index, record) in needsReview.enumerated() {
        print("| \(index + 1) | \(record.basename) | KEEP/REVIEW | \(record.decision.reason) |")
    }
    if needsReview.isEmpty {
        print("| - | - | - | No review-needed kept photos |")
    }

    let urls = reportURLs(config: config)
    guard !urls.isEmpty else {
        print("[REPORT] dry-run only, no report file written unless --report-output is provided")
        return
    }

    var lines = [String]()
    lines.append("# Screen Photos Report")
    lines.append("")
    lines.append("- Accepted JPEG: \(accepted.count)")
    lines.append("- Must drop JPEG: \(rejected.count)")
    lines.append("- Kept but review JPEG: \(needsReview.count)")
    if !rawCopied.isEmpty {
        lines.append("- Copied matching RAW: \(rawCopied.count)")
    }
    lines.append("")
    lines.append("## Must Drop / 必须筛掉")
    lines.append("")
    lines.append("| # | ID | File | Reason |")
    lines.append("|---:|---|---|---|")
    if rejected.isEmpty {
        lines.append("| - | - | - | No must-drop photos |")
    } else {
        for (index, record) in rejected.enumerated() {
            lines.append("| \(index + 1) | \(markdownEscaped(record.basename)) | \(markdownEscaped(record.filename)) | \(markdownEscaped(record.decision.reason)) |")
        }
    }
    lines.append("")
    lines.append("## Kept But Review / 保留但建议人工审查")
    lines.append("")
    lines.append("| # | ID | File | Reason |")
    lines.append("|---:|---|---|---|")
    if needsReview.isEmpty {
        lines.append("| - | - | - | No review-needed kept photos |")
    } else {
        for (index, record) in needsReview.enumerated() {
            lines.append("| \(index + 1) | \(markdownEscaped(record.basename)) | \(markdownEscaped(record.filename)) | \(markdownEscaped(record.decision.reason)) |")
        }
    }
    lines.append("")
    lines.append("## All JPEG Decisions / 全部判断")
    lines.append("")
    lines.append("| # | ID | Decision | Reason |")
    lines.append("|---:|---|---|---|")
    for (index, record) in records.enumerated() {
        let status = record.decision.accepted ? "KEEP" : "DROP"
        lines.append("| \(index + 1) | \(markdownEscaped(record.basename)) | \(status) | \(markdownEscaped(record.decision.reason)) |")
    }
    if !rawCopied.isEmpty {
        lines.append("")
        lines.append("## RAW Copied By Accepted JPEG ID")
        lines.append("")
        lines.append("| # | ID |")
        lines.append("|---:|---|")
        for (index, basename) in rawCopied.sorted().enumerated() {
            lines.append("| \(index + 1) | \(markdownEscaped(basename)) |")
        }
    }

    let reportText = lines.joined(separator: "\n")
    for url in urls {
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try reportText.write(to: url, atomically: true, encoding: .utf8)
            print("[REPORT] output: \(url.path)")
        } catch {
            print("ERROR report \(url.path): \(error.localizedDescription)")
        }
    }
}

func csvEscaped(_ value: String) -> String {
    if value.contains(",") || value.contains("\"") || value.contains("\n") {
        return "\"\(value.replacingOccurrences(of: "\"", with: "\"\""))\""
    }
    return value
}

func isoTimestamp() -> String {
    let formatter = ISO8601DateFormatter()
    return formatter.string(from: Date())
}

func writeExplainabilityOutputs(records: [ScreeningRecord], config: Config) {
    let labelsURL = config.labelsOutput
    let jsonURL = config.decisionsJSONOutput
    let feedbackByBasename = feedbackRowsByBasename(config: config)

    if let labelsURL {
        var lines = [
            "image_path,group_id,auto_decision,human_label,human_reason,left_open_prob,right_open_prob,left_visible_prob,right_visible_prob,final_score,updated_at"
        ]
        for record in records {
            let decision = record.decision.accepted ? (record.decision.review ? "review" : "keep") : "drop"
            let feedback = feedbackByBasename[record.basename]
            let values = [
                record.url.path,
                record.burst?.groupID ?? "",
                decision,
                feedback?.humanLabel ?? "",
                feedback?.humanReason ?? "",
                record.eyeState?.leftOpenProb.map { String(format: "%.4f", $0) } ?? "",
                record.eyeState?.rightOpenProb.map { String(format: "%.4f", $0) } ?? "",
                record.eyeState?.leftVisibleProb.map { String(format: "%.4f", $0) } ?? "",
                record.eyeState?.rightVisibleProb.map { String(format: "%.4f", $0) } ?? "",
                record.decision.finalScore.map { String(format: "%.4f", $0) } ?? "",
                isoTimestamp()
            ]
            lines.append(values.map(csvEscaped).joined(separator: ","))
        }
        do {
            try FileManager.default.createDirectory(at: labelsURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try lines.joined(separator: "\n").write(to: labelsURL, atomically: true, encoding: .utf8)
            print("[LABELS] output: \(labelsURL.path)")
        } catch {
            print("ERROR labels \(labelsURL.path): \(error.localizedDescription)")
        }
    }

    guard let jsonURL else { return }
    var lines = ["["]
    for (index, record) in records.enumerated() {
        let decision = record.decision.accepted ? (record.decision.review ? "review" : "keep") : "drop"
        let comma = index == records.count - 1 ? "" : ","
        let eye = record.eyeState
        let burst = record.burst
        lines.append("""
          {
            "image_path": "\(jsonEscaped(record.url.path))",
            "id": "\(jsonEscaped(record.basename))",
            "auto_decision": "\(decision)",
            "code": "\(jsonEscaped(record.decision.code))",
            "reason": "\(jsonEscaped(record.decision.reason))",
            "left_open_prob": \(eye?.leftOpenProb.map { String(format: "%.5f", $0) } ?? "null"),
            "right_open_prob": \(eye?.rightOpenProb.map { String(format: "%.5f", $0) } ?? "null"),
            "left_visible_prob": \(eye?.leftVisibleProb.map { String(format: "%.5f", $0) } ?? "null"),
            "right_visible_prob": \(eye?.rightVisibleProb.map { String(format: "%.5f", $0) } ?? "null"),
            "valid_eye_count": \(eye?.validEyeCount ?? 0),
            "eye_notes": "\(jsonEscaped(eye?.notes.joined(separator: ",") ?? ""))",
            "final_score": \(record.decision.finalScore.map { String(format: "%.5f", $0) } ?? "null"),
            "group_id": "\(jsonEscaped(burst?.groupID ?? ""))",
            "group_rank": \(burst?.rank ?? 0),
            "group_size": \(burst?.groupSize ?? 0),
            "is_group_best": \(burst?.isBestCandidate == true ? "true" : "false"),
            "group_relative_score": \(burst.map { String(format: "%.5f", $0.relativeScore) } ?? "null")
          }\(comma)
        """)
    }
    lines.append("]")
    do {
        try FileManager.default.createDirectory(at: jsonURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try lines.joined(separator: "\n").write(to: jsonURL, atomically: true, encoding: .utf8)
        print("[JSON] output: \(jsonURL.path)")
    } catch {
        print("ERROR json \(jsonURL.path): \(error.localizedDescription)")
    }
}

func priorityReviewScore(record: ScreeningRecord) -> (Double, String) {
    var score = 0.0
    var reasons = [String]()
    let decision = record.decision.accepted ? (record.decision.review ? "review" : "keep") : "drop"

    if decision == "review" {
        score += 4.0
        reasons.append("auto_review")
    }
    if let final = record.decision.finalScore {
        let uncertainty = 1.0 - min(1.0, abs(final - 0.50) * 2.0)
        score += uncertainty * 2.0
        if uncertainty > 0.65 {
            reasons.append("low_confidence")
        }
        if decision == "keep", final < 0.58 {
            score += 2.0
            reasons.append("low_score_keep")
        }
        if decision == "drop", final > 0.42 {
            score += 2.0
            reasons.append("high_score_drop")
        }
    }
    if let conflict = record.eyeState?.conflict, conflict >= 0.30 {
        score += 2.0
        reasons.append("left_right_conflict")
    }
    if let burst = record.burst, burst.groupSize > 1 {
        if burst.relativeScore < -0.20 {
            score += 2.2
            reasons.append("group_worse_than_best")
        }
        if burst.rank > max(1, burst.groupSize / 2) {
            score += 0.6
            reasons.append("lower_group_rank")
        }
    }
    if record.decision.reason.contains("未检测到可用人脸") {
        score += 1.3
        reasons.append("undetected_face")
    }
    if record.decision.reason.contains("侧脸") || record.decision.reason.contains("低头") {
        score += 1.0
        reasons.append("pose_sensitive")
    }

    let auditBucket = abs(record.basename.hashValue % 97)
    if auditBucket < 3 {
        score += 0.35
        reasons.append("random_audit")
    }

    return (score, reasons.joined(separator: ";"))
}

func writeReviewPriority(records: [ScreeningRecord], config: Config) {
    guard let output = config.reviewPriorityOutput else { return }
    let ranked = records.map { record -> (ScreeningRecord, Double, String) in
        let scored = priorityReviewScore(record: record)
        return (record, scored.0, scored.1)
    }
    .filter { $0.1 > 0.0 }
    .sorted {
        if $0.1 == $1.1 {
            return $0.0.filename.localizedStandardCompare($1.0.filename) == .orderedAscending
        }
        return $0.1 > $1.1
    }
    .prefix(50)

    var lines = ["priority_rank,image_path,id,auto_decision,priority_score,priority_reason,group_id,group_rank,group_size,final_score,decision_reason"]
    for (index, item) in ranked.enumerated() {
        let record = item.0
        let decision = record.decision.accepted ? (record.decision.review ? "review" : "keep") : "drop"
        let rankText = String(index + 1)
        let priorityText = String(format: "%.4f", item.1)
        let groupID = record.burst?.groupID ?? ""
        let groupRank = record.burst.map { String($0.rank) } ?? ""
        let groupSize = record.burst.map { String($0.groupSize) } ?? ""
        let finalScore = record.decision.finalScore.map { String(format: "%.4f", $0) } ?? ""
        let values: [String] = [
            rankText,
            record.url.path,
            record.basename,
            decision,
            priorityText,
            item.2,
            groupID,
            groupRank,
            groupSize,
            finalScore,
            record.decision.reason
        ]
        lines.append(values.map(csvEscaped).joined(separator: ","))
    }

    do {
        try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
        try lines.joined(separator: "\n").write(to: output, atomically: true, encoding: .utf8)
        print("[REVIEW_PRIORITY] output: \(output.path)")
    } catch {
        print("ERROR review priority \(output.path): \(error.localizedDescription)")
    }
}

func rawFilesByBasename(in directory: URL) -> [String: URL] {
    let files = imageFiles(in: directory, recursive: false).filter {
        rawExtensions.contains($0.pathExtension.lowercased())
    }
    return Dictionary(uniqueKeysWithValues: files.map {
        ($0.deletingPathExtension().lastPathComponent, $0)
    })
}

func copyMatchingRaw(label: String, acceptedBasenames: Set<String>, rawInput: URL, rawOutput: URL, config: Config) -> Set<String> {
    let rawByName = rawFilesByBasename(in: rawInput)
    var copied = 0
    var missing = 0
    var errors = 0
    var copiedBasenames = Set<String>()
    var staleRemoved = 0

    print("\n[\(label)] matching accepted JPEG basenames to RAW files")
    for basename in acceptedBasenames.sorted() {
        guard let raw = rawByName[basename] else {
            missing += 1
            if config.verbose {
                print("MISS \(basename).NEF - JPEG accepted but matching RAW not found")
            }
            continue
        }

        if !config.dryRun {
            do {
                try copyPreservingUniqueName(from: raw, to: rawOutput)
            } catch {
                errors += 1
                print("ERROR copy \(raw.lastPathComponent): \(error.localizedDescription)")
                continue
            }
        }
        copied += 1
        copiedBasenames.insert(basename)
        if config.verbose {
            print("KEEP \(raw.lastPathComponent) - matched accepted JPEG")
        }
    }

    if config.detectRawMissing {
        let alreadyMatched = acceptedBasenames
        let remaining = rawByName.keys.filter { !alreadyMatched.contains($0) }.sorted()
        print("[\(label)] --detect-raw-missing requested; checking \(remaining.count) RAW files without accepted JPEG match")
        for basename in remaining {
            guard let raw = rawByName[basename] else { continue }
            let decision = decide(imageAt: raw, config: config)
            if decision.accepted {
                if !config.dryRun {
                    do {
                        try copyPreservingUniqueName(from: raw, to: rawOutput)
                    } catch {
                        errors += 1
                        print("ERROR copy \(raw.lastPathComponent): \(error.localizedDescription)")
                        continue
                    }
                }
                copied += 1
                copiedBasenames.insert(basename)
            }
            if config.verbose {
                print("\(decision.accepted ? "KEEP" : "DROP") \(raw.lastPathComponent) - \(decision.reason)")
            }
        }
    }

    if !config.dryRun && errors == 0 {
        staleRemoved = syncOutputDirectory(rawOutput, keeping: copiedBasenames, extensions: rawExtensions)
    }

    print("[\(label)] accepted=\(copied) missingMatchingRaw=\(missing) copyErrors=\(errors)")
    if staleRemoved > 0 {
        print("[\(label)] removed stale output files=\(staleRemoved)")
    }
    if config.dryRun {
        print("[\(label)] dry-run only, no files copied")
    } else {
        print("[\(label)] output: \(rawOutput.path)")
    }
    return copiedBasenames
}

let config = parseArgs()
appendLearnedPreferences(config: config)
let jpegResult = process(label: "JPEG", input: config.jpegInput!, output: config.jpegOutput!, recursive: false, config: config)
var copiedRAW = Set<String>()

if let rawInput = config.rawInput, let rawOutput = config.rawOutput {
    copiedRAW = copyMatchingRaw(label: "RAW", acceptedBasenames: jpegResult.acceptedBasenames, rawInput: rawInput, rawOutput: rawOutput, config: config)
}

if config.writeMetadata {
    writeReport(records: jpegResult.records, rawCopied: copiedRAW, config: config)
    writeExplainabilityOutputs(records: jpegResult.records, config: config)
    writeReviewPriority(records: jpegResult.records, config: config)
}
