// One line of the Settings page: a switch, an action, or a menu.
import QtQuick
import QtQuick.Layouts

ModelButton {
    id: setting
    // The shared model, for the chevron's glyph.
    required property var m
    property var row
    property real indent: 0
    readonly property var p: row.proxy
    readonly property bool isSwitch: row.kind === "toggle"
    readonly property bool isAction: !isSwitch && row.kind !== "menu"
    visible: p.shown
    enabled: p.enabled
    implicitHeight: 44
    // A switch row acts on its check state (see ModelButton); the other rows on the click.
    onClicked: if (!isSwitch) Scene.press(this, p)
    checkable: isSwitch
    on: isSwitch && p.checked
    onRequested: Scene.press(this, p)
    Accessible.role: isSwitch ? Accessible.CheckBox : Accessible.Button
    Accessible.name: p.text
    Accessible.description: p.toolTip !== p.text ? p.toolTip : ""
    Hint { text: setting.p.toolTip !== setting.p.text ? setting.p.toolTip : "" }
    background: Rectangle {
        anchors.fill: parent
        anchors.leftMargin: setting.indent
        radius: Look.t.radiusControl
        color: setting.pressed && setting.enabled ? Look.t.control_pressed
             : setting.hovered && setting.enabled ? Look.t.control_surface_alt : "transparent"
        Rectangle {
            objectName: "hcPressOutline"
            anchors.fill: parent
            anchors.margins: 2
            radius: Math.max(0, parent.radius - 2)
            color: "transparent"
            border.width: 2
            border.color: Look.t.hover_text
            visible: setting.pressed && setting.enabled && Look.t.highContrast
        }
        FocusRing { control: setting; outset: 0 }
    }
    contentItem: RowLayout {
        spacing: 12
        Text {
            textFormat: Text.PlainText
            text: setting.p.text
            color: !setting.enabled ? Look.t.action_disabled_text
                 : setting.pressed && Look.t.highContrast ? Look.t.hover_text : Look.t.text_primary
            font.pixelSize: Look.fsBody
            elide: Text.ElideRight
            leftPadding: 10 + setting.indent
            Layout.fillWidth: true
        }
        Toggle {
            visible: setting.isSwitch
            proxy: setting.p
            // The row is the control; the switch only shows the state.
            enabled: false
            live: setting.enabled
            activeFocusOnTab: false
            Accessible.ignored: true
            Layout.rightMargin: 10
        }
        Chevron {
            visible: !setting.isSwitch && setting.enabled && Look.hasIcons
            m: setting.m
            color: setting.pressed && Look.t.highContrast ? Look.t.hover_text
                 : setting.hovered ? Look.t.text_primary
                 : Look.t.text_muted
            text: setting.row.kind === "menu" ? setting.m.glyphs.expand : setting.m.glyphs.next
            Behavior on color { ColorAnimation { duration: Look.t.motionRow } }
            Layout.rightMargin: 12
            Layout.alignment: Qt.AlignVCenter
            Accessible.ignored: true
        }
    }
}
