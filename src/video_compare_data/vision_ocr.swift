import Foundation
import ImageIO
import Vision

struct Batch: Decodable {
    let paths: [String]
    let languages: [String]
}

struct TextLine: Encodable {
    let text: String
    let confidence: Float
    let bbox: [Int]
}

struct Frame: Encodable {
    let lines: [TextLine]
    var error: String? = nil
}

func recognize(_ path: String, languages: [String]) -> Frame {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        return Frame(lines: [], error: "could not read image")
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = languages
    do {
        try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    } catch {
        return Frame(lines: [], error: error.localizedDescription)
    }
    let lines: [TextLine] = (request.results ?? []).compactMap { observation in
        guard let candidate = observation.topCandidates(1).first else { return nil }
        let box = observation.boundingBox
        let x = Int(box.minX * CGFloat(image.width))
        let y = Int((1 - box.maxY) * CGFloat(image.height))
        let width = Int(box.width * CGFloat(image.width))
        let height = Int(box.height * CGFloat(image.height))
        return TextLine(text: candidate.string, confidence: candidate.confidence * 100,
                        bbox: [x, y, x + width, y + height])
    }
    return Frame(lines: lines)
}

let input = URL(fileURLWithPath: CommandLine.arguments[1])
let batch = try JSONDecoder().decode(Batch.self, from: Data(contentsOf: input))
let frames = batch.paths.map { path in
    autoreleasepool { recognize(path, languages: batch.languages) }
}
FileHandle.standardOutput.write(try JSONEncoder().encode(frames))
