// A caption with a `tip` is a tab stop that shows it on focus, as hovering does. A caption
// beside a control that shows the same help on its own focus sets `focusable: false`.
import QtQuick

MutedText {
    id: caption
    property string tip: ""
    property bool focusable: caption.tip !== ""
    readonly property bool ringed: focusable && activeFocus
    activeFocusOnTab: focusable
    Hint { text: caption.tip; focused: caption.ringed }
    Rectangle {
        anchors.fill: parent
        anchors.margins: -3
        radius: 4
        color: "transparent"
        border.width: 2
        border.color: Look.t.focus_ring
        visible: caption.ringed
    }
}
