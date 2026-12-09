// The heading of a card.
import QtQuick

Text {
    id: txt
    textFormat: Text.PlainText
    color: Look.t.text_primary
    font.pixelSize: Look.fsBody
    font.weight: Font.DemiBold
    font.capitalization: Font.AllUppercase
    Accessible.role: Accessible.Heading
    property int _trackedPx: -1
    function _syncTracking() {
        const px = font.pixelSize
        if (px === _trackedPx || px <= 0)
            return
        _trackedPx = px
        font.letterSpacing = Look.capsTracking(px)
    }
    onFontChanged: _syncTracking()
    Component.onCompleted: _syncTracking()
    Connections {
        target: Look
        function onTChanged() { txt._trackedPx = -1; txt._syncTracking() }
    }
}
