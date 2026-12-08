// Running text of a dialog scene: wraps to the width the layout gives it.
import QtQuick
import QtQuick.Layouts

Text {
    id: txt
    textFormat: Text.PlainText
    color: Look.t.text_primary
    font.pixelSize: Look.fsBody
    lineHeightMode: Text.FixedHeight
    lineHeight: font.pixelSize * Look.leading(font.pixelSize)
    wrapMode: Text.Wrap
    Layout.fillWidth: true
    property int _trackedPx: -1
    function _syncTracking() {
        const px = font.pixelSize
        if (px === _trackedPx || px <= 0)
            return
        _trackedPx = px
        font.letterSpacing = Look.tracking(px)
    }
    onFontChanged: _syncTracking()
    Component.onCompleted: _syncTracking()
    Connections {
        target: Look
        function onTChanged() { txt._trackedPx = -1; txt._syncTracking() }
    }
}
