// A state told by shape as well as colour: a check disc when fine, a triangle with "!" to
// look at, a disc with "!" for a fault, a ring while idle.
import QtQuick

Canvas {
    id: mark
    property string level: "idle"
    implicitWidth: 14
    implicitHeight: 14
    Accessible.ignored: true
    onLevelChanged: requestPaint()
    // The mark is drawn in theme colours, so a new theme draws it again.
    Connections {
        target: Look
        function onTChanged() { mark.requestPaint() }
    }
    onPaint: {
        const ctx = getContext("2d")
        const s = width
        const ink = Look.t.app_surface
        ctx.reset()
        ctx.lineCap = "round"
        ctx.lineJoin = "round"
        if (level === "ok" || level === "bad") {
            ctx.fillStyle = level === "ok" ? Look.t.status_ok_dot : Look.t.status_bad_text
            ctx.beginPath()
            ctx.arc(s / 2, s / 2, s / 2, 0, 2 * Math.PI)
            ctx.fill()
        } else if (level === "warn") {
            ctx.fillStyle = Look.t.status_warn_border
            ctx.beginPath()
            ctx.moveTo(s / 2, 0.04 * s)
            ctx.lineTo(0.98 * s, 0.92 * s)
            ctx.lineTo(0.02 * s, 0.92 * s)
            ctx.closePath()
            ctx.fill()
        } else {
            ctx.strokeStyle = Look.t.text_dim
            ctx.lineWidth = 2
            ctx.beginPath()
            ctx.arc(s / 2, s / 2, s / 2 - 1, 0, 2 * Math.PI)
            ctx.stroke()
            return
        }
        ctx.strokeStyle = ink
        ctx.lineWidth = Math.max(1.4, s / 9)
        ctx.beginPath()
        if (level === "ok") {
            ctx.moveTo(0.24 * s, 0.52 * s)
            ctx.lineTo(0.42 * s, 0.70 * s)
            ctx.lineTo(0.78 * s, 0.30 * s)
            ctx.stroke()
            return
        }
        const top = level === "warn" ? 0.36 : 0.24
        ctx.moveTo(s / 2, top * s)
        ctx.lineTo(s / 2, (top + 0.28) * s)
        ctx.stroke()
        ctx.fillStyle = ink
        ctx.beginPath()
        ctx.arc(s / 2, (top + 0.44) * s, ctx.lineWidth * 0.6, 0, 2 * Math.PI)
        ctx.fill()
    }
}
