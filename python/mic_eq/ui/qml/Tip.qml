// A tooltip in the theme: long help text wraps, and it does not fade.
import QtQuick
import QtQuick.Controls.Basic

ToolTip {
    id: tip
    padding: 10
    // Declarative callers bind `shown` instead of `visible` so chaining evaluates elapsed time
    // imperatively at request time and expires cleanly after 600 ms.
    property bool shown: false
    onShownChanged: {
        if (shown) {
            const handedOff = Scene.openTip !== null && Scene.openTip !== tip && Scene.openTip.visible
            if (handedOff) {
                Scene.tipClosedAt = Date.now()
                Scene.openTip.close()
            }
            delay = handedOff || Date.now() - Scene.tipClosedAt < 600 ? 0 : 500
            open()
        } else {
            if (visible)
                Scene.tipClosedAt = Date.now()
            close()
        }
    }
    onVisibleChanged: if (visible) Scene.openTip = tip
    onClosed: {
        Scene.tipClosedAt = Date.now()
        if (Scene.openTip === tip)
            Scene.openTip = null
    }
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
        text: tip.text
        textFormat: Text.PlainText
        color: Look.t.text_primary
        font.pixelSize: Look.fsCaption
        font.letterSpacing: Look.tracking(Look.fsCaption)
        lineHeightMode: Text.ProportionalHeight
        wrapMode: Text.Wrap
        width: Math.min(implicitWidth, 360)
        function _syncLeading() {
            const wrapped = lineCount > 1
            const nextMode = wrapped ? Text.FixedHeight : Text.ProportionalHeight
            const nextHeight = wrapped ? Look.fsCaption * Look.leading(Look.fsCaption) : 1
            if (lineHeightMode !== nextMode)
                lineHeightMode = nextMode
            if (Math.abs(lineHeight - nextHeight) > 0.001)
                lineHeight = nextHeight
        }
        onLineCountChanged: _syncLeading()
        onFontChanged: _syncLeading()
        Component.onCompleted: _syncLeading()
        Connections {
            target: Look
            function onTChanged() { label._syncLeading() }
        }
    }
    background: Rectangle {
        color: Look.t.control_surface
        border.color: Look.t.border_strong
        radius: Look.t.radiusControl
    }
}
