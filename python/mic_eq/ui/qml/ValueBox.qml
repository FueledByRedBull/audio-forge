// A number field on a shared command (`proxy`), or a read-only `display` beside it.
import QtQuick

Rectangle {
    id: box
    // The shared model, for the Undo and Redo the field forwards.
    required property var m
    property var proxy
    property var display: null
    // Shown muted after the value, outside the text that is edited.
    property string unit: ""
    readonly property var source: display ? display : proxy
    readonly property bool hcDisabled: !(proxy ? proxy.enabled : false) && Look.t.highContrast
    implicitWidth: 92
    implicitHeight: 30
    radius: Look.t.radiusControl
    color: box.hcDisabled ? Look.t.action_disabled_surface : Look.t.control_surface
    border.color: box.hcDisabled ? Look.t.action_disabled_border : Look.t.control_edge
    Hint { text: box.proxy ? box.proxy.toolTip : ""; focused: input.activeFocus && !input.readOnly }
    FocusRing { visible: input.activeFocus && !input.readOnly }
    Text {
        id: unitText
        visible: box.unit !== ""
        anchors.right: parent.right
        anchors.rightMargin: 8
        anchors.verticalCenter: parent.verticalCenter
        text: box.unit
        textFormat: Text.PlainText
        color: box.hcDisabled ? Look.t.action_disabled_text : Look.t.text_muted
        font.pixelSize: Look.fsCaption
        Accessible.ignored: true
    }
    TextInput {
        id: input
        anchors.fill: parent
        anchors.margins: 6
        anchors.rightMargin: box.unit !== "" ? unitText.implicitWidth + 12 : 6
        horizontalAlignment: box.unit !== "" ? TextInput.AlignRight : TextInput.AlignHCenter
        verticalAlignment: TextInput.AlignVCenter
        text: box.source ? box.source.text : ""
        readOnly: box.display !== null
        // A display is read, not edited: no Tab stop. A click still focuses it, so Ctrl+C copies.
        activeFocusOnTab: !readOnly
        enabled: box.proxy ? box.proxy.enabled : false
        color: box.hcDisabled ? Look.t.action_disabled_text : Look.t.text_primary
        selectionColor: Look.t.accent
        selectedTextColor: Look.t.text_on_accent
        selectByMouse: true
        clip: true
        font.pixelSize: Look.fsBody
        font.features: { "tnum": 1 }
        Accessible.role: Accessible.EditableText
        Accessible.name: box.proxy ? box.proxy.name : ""
        Accessible.description: box.proxy ? box.proxy.toolTip : ""
        onEditingFinished: if (!readOnly && text !== box.source.text) box.proxy.setText(text)
        Keys.onUpPressed: step(1)
        Keys.onDownPressed: step(-1)
        // The field claims Ctrl+Z and Ctrl+Shift+Z whatever its history holds, so the keys arrive
        // here. With no typing to take back, forward exactly the window's own shortcuts
        // (Edit > Undo, Edit > Redo in main_window.py), so a box behaves like the page around it.
        Keys.onPressed: event => {
            if (event.key !== Qt.Key_Z)
                return
            const undo = event.modifiers === Qt.ControlModifier && !canUndo
            const redo = event.modifiers === (Qt.ControlModifier | Qt.ShiftModifier) && !canRedo
            if (undo || redo) {
                (undo ? box.m.presets.undo : box.m.presets.redo).click()
                event.accepted = true
            }
        }
        // Put the shown value back; the abandoned text is never applied.
        Keys.onEscapePressed: event => {
            if (readOnly || text === box.source.text)
                event.accepted = false
            else
                text = Qt.binding(() => box.source ? box.source.text : "")
        }
        // Only a focused editable field steps, so the page can scroll past the rest.
        WheelHandler {
            enabled: input.activeFocus && !input.readOnly
            onWheel: event => input.step(event.angleDelta.y > 0 ? 1 : -1)
        }
        function step(direction) {
            if (!readOnly) {
                box.proxy.setValue(box.proxy.value + direction * box.proxy.step)
                box.proxy.released()
            }
        }
    }
}
