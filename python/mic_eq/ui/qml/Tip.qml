// A tooltip in the theme: long help text wraps, and it does not fade.
import QtQuick
import QtQuick.Controls.Basic

ToolTip {
    id: tip
    padding: 10
    // Fast subtle fade-in; instant dismiss on exit so Esc/Tab/hover-leave clear immediately.
    enter: Transition {
        NumberAnimation {
            property: "opacity"
            from: 0
            to: 1
            duration: Math.round(Look.t.motionCrossfade * 0.75)
            easing.type: Easing.OutCubic
        }
    }
    exit: null
    contentItem: Text {
        id: label
        readonly property bool multiLine: tip.text.indexOf("\n") >= 0 || tipMetrics.advanceWidth(tip.text) > 360
        text: tip.text
        textFormat: Text.PlainText
        color: Look.t.text_primary
        font.pixelSize: Look.fsCaption
        font.letterSpacing: Look.tracking(Look.fsCaption)
        lineHeightMode: multiLine ? Text.FixedHeight : Text.ProportionalHeight
        lineHeight: multiLine ? Look.fsCaption * Look.leading(Look.fsCaption) : 1
        wrapMode: Text.Wrap
        width: Math.min(implicitWidth, 360)
        FontMetrics {
            id: tipMetrics
            font: label.font
        }
    }
    background: Rectangle {
        color: Look.t.control_surface
        border.color: Look.t.border_strong
        radius: Look.t.radiusControl
    }
}
