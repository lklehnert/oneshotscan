// Typeset three fictional A4 pages for the simulator. No camera or user files.
import AppKit

let pages = [
    ("Field day", "A morning on the marsh trail", [
        ("07:30", "Meet at the trailhead", "Pick up a map and a pair of binoculars."),
        ("08:00", "Walk the reed beds", "Watch for herons along the water’s edge."),
        ("09:15", "Break at the hide", "Bring a snack and a hot drink."),
        ("09:45", "Count shorebirds", "Work in pairs along the south bank."),
        ("11:00", "Compare field notes", "Meet at the picnic tables by the bridge.")
    ]),
    ("Packing list", "What to bring on the walk", [
        ("01", "Waterproof boots", "The path can be muddy after rain."),
        ("02", "Light jacket", "Expect a breeze on the boardwalk."),
        ("03", "Water and a snack", "Refill your bottle at the trailhead."),
        ("04", "Field notebook", "A pencil works well on damp paper."),
        ("05", "Binoculars", "Loan pairs are available at check-in.")
    ]),
    ("Bird count", "South bank observations", [
        ("12", "Mallard", "Feeding in the shallows near the bridge."),
        ("08", "Northern lapwing", "Resting on the exposed mudflats."),
        ("06", "Common snipe", "Sheltering at the edge of the reeds."),
        ("03", "Grey heron", "Fishing in the channel by the hide."),
        ("02", "Little egret", "Crossing the inlet at low tide.")
    ])
]

for (index, page) in pages.enumerated() {
    let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 1240, pixelsHigh: 1754,
                                 bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
                                 isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    let context = NSGraphicsContext(bitmapImageRep: image)!
    NSGraphicsContext.current = context
    let ink = NSColor(srgbRed: 0.07, green: 0.16, blue: 0.17, alpha: 1)
    let accent = [
        NSColor(srgbRed: 0.03, green: 0.36, blue: 0.32, alpha: 1),
        NSColor(srgbRed: 0.66, green: 0.27, blue: 0.10, alpha: 1),
        NSColor(srgbRed: 0.11, green: 0.28, blue: 0.5, alpha: 1)
    ][index]
    func block(_ x: Int, _ y: Int, _ width: Int, _ height: Int, _ color: NSColor) {
        color.setFill()
        NSRect(x: x, y: 1754 - y - height, width: width, height: height).fill()
    }
    func line(_ value: String, _ x: Int, _ y: Int, _ size: CGFloat, _ font: String, _ color: NSColor) {
        let attributes: [NSAttributedString.Key: Any] = [
            .font: NSFont(name: font, size: size)!, .foregroundColor: color
        ]
        let bounds = (value as NSString).size(withAttributes: attributes)
        precondition(CGFloat(x) + bounds.width < 1160, value)
        (value as NSString).draw(at: NSPoint(x: CGFloat(x), y: 1754 - CGFloat(y) - bounds.height), withAttributes: attributes)
    }
    block(0, 0, 1240, 1754, .white)
    block(90, 90, 1060, 12, accent)
    line("WETLANDS     /     FIELD CLUB", 90, 133, 34, "HelveticaNeue-Bold", accent)
    line("15 MAY 2027", 933, 133, 32, "HelveticaNeue", ink)
    line(page.0, 84, 235, 126, "Georgia-Bold", ink)
    line(page.1, 92, 408, 49, "Georgia-Italic", accent)
    for (row, item) in page.2.enumerated() {
        let y = 560 + 196 * row
        block(90, y, 1060, 2, .lightGray)
        line(item.0, 90, y + 38, 48, "HelveticaNeue-Bold", accent)
        line(item.1, 290, y + 36, 48, "HelveticaNeue-Bold", ink)
        line(item.2, 290, y + 108, 40, "HelveticaNeue", ink)
    }
    block(90, 1540, 1060, 4, accent)
    line("Marsh trail     /     Spring walks", 90, 1580, 36, "HelveticaNeue", ink)
    line("0\(index + 1)    /    03", 991, 1580, 33, "HelveticaNeue-Bold", accent)
    context.flushGraphics()
    try image.representation(using: .jpeg, properties: [.compressionFactor: 0.90])!
        .write(to: URL(fileURLWithPath: "page-\(index + 1).jpg"))
}
