// A heading: set tight by its size, in Windows' display face at the title and display sizes
// where it is installed, and on a tight line when it wraps. `font.pixelSize` is the size.
import QtQuick

Text {
    id: txt
    textFormat: Text.PlainText
    color: Look.t.text_primary
    font.pixelSize: Look.fsTitle
    font.weight: Font.DemiBold
    lineHeightMode: wrapMode === Text.NoWrap ? Text.ProportionalHeight : Text.FixedHeight
    lineHeight: wrapMode === Text.NoWrap ? 1 : font.pixelSize * Look.leading(font.pixelSize)
    property int _trackedPx: -1
    function _syncType() {
        const px = font.pixelSize
        if (px === _trackedPx || px <= 0)
            return
        _trackedPx = px
        font.family = px >= Look.fsTitle ? Look.displayFamily : Application.font.family
        font.letterSpacing = Look.tracking(px)
    }
    onFontChanged: _syncType()
    Component.onCompleted: _syncType()
    Connections {
        target: Look
        function onTChanged() { txt._trackedPx = -1; txt._syncType() }
        function onDisplayFamilyChanged() { txt._trackedPx = -1; txt._syncType() }
    }
}
