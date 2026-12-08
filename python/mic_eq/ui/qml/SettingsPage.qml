// Settings page: the audio input choices, then a card of lines for each group of settings.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Templates as T

Page {
    id: settingsPage
    objectName: "settingsPage"
    // The shared model.
    required property var m
    // Cap card width on wide windows so labels stay close to their switches and chevrons.
    readonly property int cardMaxWidth: 760

    // The line that records the global mute shortcut: pressed, it takes the next key combination.
    // Esc, moving focus away or the page closing cancels. A combination the shortcut cannot use
    // keeps it recording and says why; one the desktop refuses ends it with the reason.
    component HotkeyRow: T.AbstractButton {
        id: field
        required property var p
        readonly property bool capturing: p.capturing
        implicitHeight: Math.max(44, lines.implicitHeight + 16)
        activeFocusOnTab: true
        focusPolicy: Qt.StrongFocus
        onClicked: if (!capturing) {
            forceActiveFocus(Qt.OtherFocusReason)  // the keys go to the item with focus
            p.begin()
        }
        onActiveFocusChanged: if (!activeFocus) p.cancel()
        // Recording let go of the global key; a hidden or removed row must not keep it away.
        onVisibleChanged: if (!visible) p.cancel()
        Component.onDestruction: if (p) p.cancel()
        Accessible.role: Accessible.Button
        Accessible.name: capturing ? "Mute shortcut: press the new key combination, or Escape to cancel" : p.text
        Accessible.description: p.error !== "" ? p.error : p.toolTip
        Hint { text: field.p.toolTip }
        // Window shortcuts must not take the keys being recorded.
        Keys.onShortcutOverride: event => { event.accepted = field.capturing }
        Keys.onPressed: event => {
            if (!field.capturing) {
                if ((event.key === Qt.Key_Return || event.key === Qt.Key_Enter) && !event.isAutoRepeat) {
                    field.p.begin()
                    event.accepted = true
                }
                return
            }
            event.accepted = true
            if (event.isAutoRepeat)
                return
            if (event.key === Qt.Key_Escape && event.modifiers === Qt.NoModifier)
                field.p.cancel()
            else
                field.p.submit(event.key, event.modifiers)
        }
        background: Rectangle {
            radius: Look.t.radiusControl
            color: field.hovered ? Look.t.control_surface_alt : "transparent"
            FocusRing { control: field; outset: 0 }
        }
        contentItem: ColumnLayout {
            id: lines
            spacing: 4
            RowLayout {
                spacing: 12
                Layout.fillWidth: true
                Text {
                    textFormat: Text.PlainText
                    text: "Mute shortcut"
                    color: Look.t.text_primary
                    font.pixelSize: Look.fsBody
                    elide: Text.ElideRight
                    leftPadding: 10
                    Layout.fillWidth: true
                }
                Rectangle {
                    implicitWidth: keys.implicitWidth + 20
                    implicitHeight: keys.implicitHeight + 10
                    radius: Look.t.radiusControl
                    color: Look.t.control_surface
                    border.width: field.capturing ? 2 : 1
                    border.color: field.capturing ? Look.t.accent : Look.t.control_edge
                    Layout.rightMargin: 10
                    Layout.maximumWidth: field.width / 2
                    Text {
                        id: keys
                        anchors.centerIn: parent
                        width: Math.min(implicitWidth, parent.width - 20)
                        textFormat: Text.PlainText
                        text: field.capturing ? "Press keys..." : field.p.shortcut
                        color: field.capturing ? Look.t.text_muted : Look.t.text_primary
                        font.pixelSize: Look.fsBody
                        elide: Text.ElideRight
                    }
                }
            }
            Text {
                visible: text !== ""
                textFormat: Text.PlainText
                text: field.p.error !== "" ? field.p.error
                    : field.capturing ? "Press the new key combination with Ctrl, Alt, Shift or Win. Esc cancels." : ""
                color: field.p.error !== "" ? Look.t.status_bad_text : Look.t.text_muted
                font.pixelSize: Look.fsCaption
                wrapMode: Text.Wrap
                leftPadding: 10
                rightPadding: 10
                Layout.fillWidth: true
            }
        }
    }

    Heading {
        objectName: "settingsTitle"
        text: "Settings"
        Layout.topMargin: 4
        Layout.leftMargin: 2
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }
    Surface {
        objectName: "settingsInputCard"
        Layout.fillWidth: true
        Layout.maximumWidth: settingsPage.cardMaxWidth
        Title { text: "Audio input" }
        Repeater {
            model: settingsPage.m.settings.input
            delegate: ControlRow {
                required property var modelData
                m: settingsPage.m
                row: modelData
                Layout.maximumWidth: 560
                Layout.leftMargin: 10
            }
        }
    }
    Repeater {
        model: settingsPage.m.settings.cards
        delegate: Surface {
            id: menuCard
            required property var modelData
            objectName: "settingsCard_" + modelData.title.toLowerCase().replace(/\s+/g, "_")
            spacing: 2
            Layout.fillWidth: true
            Layout.maximumWidth: settingsPage.cardMaxWidth
            Title { text: menuCard.modelData.title; bottomPadding: 10 }
            Repeater {
                model: menuCard.modelData.rows
                delegate: Loader {
                    id: line
                    required property var modelData
                    visible: modelData.proxy.shown
                    Layout.fillWidth: true
                    sourceComponent: modelData.kind === "hotkey" ? hotkeyLine : settingLine
                    Component {
                        id: settingLine
                        SettingRow { m: settingsPage.m; row: line.modelData }
                    }
                    Component {
                        id: hotkeyLine
                        HotkeyRow { p: line.modelData.proxy }
                    }
                }
            }
        }
    }
}
