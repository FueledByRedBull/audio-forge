// A line icon drawn from SVG path data on a square grid of `grid` units, so it needs no
// icon font and follows the theme's colours.
import QtQuick

Canvas {
    id: icon
    property string path
    property color stroke: Look.t.tile_icon
    property real grid: 18
    property real lineWidth: 1.5
    implicitWidth: 16
    implicitHeight: 16
    Accessible.ignored: true
    onPathChanged: requestPaint()
    onStrokeChanged: requestPaint()
    onPaint: {
        const ctx = getContext("2d")
        ctx.reset()
        ctx.scale(width / grid, height / grid)
        ctx.lineWidth = lineWidth
        ctx.lineCap = "round"
        ctx.lineJoin = "round"
        ctx.strokeStyle = stroke
        ctx.path = path
        ctx.stroke()
    }
}
