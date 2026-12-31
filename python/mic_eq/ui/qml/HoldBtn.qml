// Held by the mouse, by Space or by the B on its keycap, it plays the voice without the
// equalizer; letting go, or losing the press, the focus or the view, returns it. Only the
// item that began a hold ends it.
import QtQuick

PushButton {
    id: hold
    property var proxy
    property bool holding: false
    // A hold ended elsewhere (an edit, Stop, the window going away) is no longer this button's.
    readonly property bool held: proxy ? proxy.held : false
    onHeldChanged: if (!held) holding = false
    // Latched by assistive technology instead of held: no press to lose, so only a new
    // press, the button hiding or being disabled, Stop and the like end it.
    readonly property bool latched: proxy ? proxy.latched : false
    function begin() {
        if (latched) {
            proxy.release()
        } else if (!holding && proxy && proxy.enabled) {
            proxy.press()
            holding = proxy.held
        }
    }
    function end() {
        if (holding) {
            holding = false
            proxy.release()
        }
    }
    function endAll() {
        end()
        if (latched)
            proxy.release()
    }
    function holdKey(event) {
        return event.key === Qt.Key_Space
            || (event.key === Qt.Key_B && event.modifiers === Qt.NoModifier)
    }
    // Measured in the held look's weight, so a hold does not reflow the header.
    TextMetrics {
        id: fullLabel
        text: hold.proxy ? hold.proxy.text : ""
        font.pixelSize: Look.fsBody
        font.weight: Font.DemiBold
    }
    TextMetrics {
        id: shortLabel
        text: hold.proxy ? hold.proxy.shortText : ""
        font: fullLabel.font
    }
    readonly property real shortWidth: leftPadding + Math.ceil(shortLabel.advanceWidth) + rightPadding
    // Short of room for the whole label, it says Hold beside its keycap; never less.
    text: !proxy ? "" : availableWidth >= Math.ceil(fullLabel.advanceWidth) ? proxy.text : proxy.shortText
    enabled: proxy ? proxy.enabled : false
    look: held ? "soft" : "plain"
    leftPadding: 12
    rightPadding: 8 + keycap.width + 8
    implicitWidth: leftPadding + Math.ceil(fullLabel.advanceWidth) + rightPadding
    onPressedChanged: pressed ? begin() : end()
    onCanceled: end()
    onActiveFocusChanged: if (!activeFocus) end()
    onVisibleChanged: if (!visible) endAll()
    onEnabledChanged: if (!enabled) endAll()
    Keys.onPressed: event => {
        if (holdKey(event)) {
            event.accepted = true
            if (!event.isAutoRepeat)
                begin()
        }
    }
    Keys.onReleased: event => {
        if (event.key === Qt.Key_Space || event.key === Qt.Key_B) {
            event.accepted = true
            if (!event.isAutoRepeat)
                end()
        }
    }
    Accessible.name: proxy ? proxy.name : ""
    Accessible.description: proxy ? proxy.accessibleDescription : ""
    // Assistive technology cannot hold a button, so activating it latches the comparison
    // on and activating it again returns.
    function latch() {
        if (!proxy)
            return
        const before = latched
        holding = false
        if (before)
            proxy.release()
        else
            proxy.latch()
        if (proxy.latched !== before)
            proxy.announceLatch(proxy.latched)
    }
    // The check state is the model's, as in ModelButton: it only tells assistive technology
    // which voice is playing, and a click's toggle is put back.
    checkable: true
    checked: held
    onCheckedChanged: if (checked !== held) checked = Qt.binding(() => hold.held)
    Accessible.onPressAction: latch()
    Accessible.onToggleAction: latch()
    Hint { text: hold.proxy ? hold.proxy.toolTip : "" }
    EscChip {
        id: keycap
        objectName: "holdKeycap"
        text: hold.proxy ? hold.proxy.keycap : ""
        radius: Math.max(4, Look.t.radiusControl - 4)
        anchors.right: parent.right
        anchors.rightMargin: 8
        anchors.verticalCenter: parent.verticalCenter
    }
}
