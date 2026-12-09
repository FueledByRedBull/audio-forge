// A heading over a group in the sidebar, or over a card on a page.
import QtQuick

Text {
    id: txt
    textFormat: Text.PlainText
    color: Look.t.text_primary
    font.pixelSize: Look.fsBody
    font.weight: Font.DemiBold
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
