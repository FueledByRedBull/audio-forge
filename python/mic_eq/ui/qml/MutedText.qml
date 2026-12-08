// Secondary text: labels, captions and notes in the muted colour. Tracked by its size; text
// that wraps takes the line height of running text, text on one line keeps its own.
import QtQuick

Text {
    id: txt
    textFormat: Text.PlainText
    color: Look.t.text_muted
    font.pixelSize: Look.fsBody
    lineHeightMode: wrapMode === Text.NoWrap ? Text.ProportionalHeight : Text.FixedHeight
    lineHeight: wrapMode === Text.NoWrap ? 1 : font.pixelSize * Look.leading(font.pixelSize)
    elide: Text.ElideRight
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
