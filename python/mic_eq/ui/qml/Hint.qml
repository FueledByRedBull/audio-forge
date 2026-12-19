// Hovering the parent or moving keyboard focus onto it shows the help; a click does not.
import QtQuick
import QtQuick.Templates as T

HoverHandler {
    property string text: ""
    property bool shown: true
    property bool focused: (parent as T.Control)?.visualFocus === true
    onHoveredChanged: sync()
    onFocusedChanged: sync()
    onShownChanged: sync()
    function sync() {
        if ((hovered || focused) && shown)
            Scene.showTip(parent, text)
        else
            Scene.hideTip(parent)
    }
}
