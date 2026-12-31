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
    readonly property string rawText: source ? source.text : ""
    // Some proxies (e.g. EQ frequency) include the unit inside source.text for assistive text.
    // Paint the numeric part bright and the unit muted at rest, while keeping the real TextInput
    // value intact for screen readers and editing.
    readonly property bool hasInlineUnit: box.unit !== "" && box.rawText.endsWith(" " + box.unit)
    readonly property string valueOnlyText: box.hasInlineUnit
                                          ? box.rawText.slice(0, -(box.unit.length + 1))
                                          : box.rawText
    readonly property bool showSplitUnit: box.hasInlineUnit && !input.activeFocus
    readonly property bool hcDisabled: Look.hcDisabled(Look.proxyEnabled(proxy, false))
    implicitWidth: 92
    implicitHeight: 32
    radius: Look.t.radiusControl
    color: box.hcDisabled ? Look.t.action_disabled_surface : Look.t.control_surface
    border.color: box.hcDisabled ? Look.t.action_disabled_border
                : input.activeFocus && !input.readOnly ? (Look.t.highContrast ? Look.t.focus_ring : Look.t.accent)
                : boxHover.hovered && !Look.t.highContrast ? Look.t.text_muted
                : Look.t.control_edge
    Behavior on border.color { ColorAnimation { duration: Look.t.motionRow } }
    HoverHandler {
        id: boxHover
        enabled: !input.readOnly && input.enabled
    }
    // Recessed precision well: dark inner lip at top and subtle bottom catchlight.
    Rectangle {
        visible: !box.hcDisabled && !Look.t.highContrast
        x: Math.max(4, parent.radius)
        y: 1
        width: Math.max(0, parent.width - 2 * x)
        height: 1
        color: Qt.alpha(Look.t.window_ground, 0.35)
    }
    Rectangle {
        visible: !box.hcDisabled && !Look.t.highContrast
        x: Math.max(4, parent.radius)
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 1
        width: Math.max(0, parent.width - 2 * x)
        height: 1
        color: Look.t.card_highlight
    }
    Hint { text: box.proxy ? box.proxy.toolTip : ""; focused: input.activeFocus && !input.readOnly }
    FocusRing { visible: input.activeFocus && !input.readOnly }
    Text {
        id: unitText
        visible: box.unit !== "" && !(box.hasInlineUnit && input.activeFocus)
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
        anchors.topMargin: 6
        anchors.bottomMargin: 6
        anchors.leftMargin: 8
        anchors.rightMargin: unitText.visible ? unitText.implicitWidth + 12 : 8
        horizontalAlignment: TextInput.AlignRight
        verticalAlignment: TextInput.AlignVCenter
        text: box.rawText
        readOnly: box.display !== null
        // A display is read, not edited: no Tab stop. A click still focuses it, so Ctrl+C copies.
        activeFocusOnTab: !readOnly
        enabled: box.proxy ? box.proxy.enabled : false
        color: box.showSplitUnit ? "transparent"
             : box.hcDisabled ? Look.t.action_disabled_text : Look.t.text_primary
        selectionColor: Look.t.accent
        selectedTextColor: Look.t.text_on_accent
        selectByMouse: true
        clip: true
        font.pixelSize: Look.fsBody + 1
        font.weight: Font.Medium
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
    TextInput {
        id: splitValueDisplay
        visible: box.showSplitUnit
        anchors.left: parent.left
        anchors.leftMargin: 8
        anchors.right: unitText.left
        anchors.rightMargin: 4
        anchors.verticalCenter: parent.verticalCenter
        horizontalAlignment: TextInput.AlignRight
        verticalAlignment: TextInput.AlignVCenter
        text: box.valueOnlyText
        readOnly: true
        enabled: false
        activeFocusOnTab: false
        selectByMouse: false
        clip: true
        color: box.hcDisabled ? Look.t.action_disabled_text : Look.t.text_primary
        font.pixelSize: Look.fsBody + 1
        font.weight: Font.Medium
        font.features: { "tnum": 1 }
        Accessible.ignored: true
    }
}
