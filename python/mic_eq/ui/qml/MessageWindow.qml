// A message box: its glyph and title, the message, an optional check and a row of buttons.
// The dialog service (dialogs.py) passes everything in and hears the answer through `vm`.
// Enter presses the focused button, which starts as the default; Esc and closing the window
// answer with the escape button.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts

Window {
    id: root

    required property var vm
    required property string message
    // The message as plain words, for assistive technology when `rich` shows markup.
    required property string spokenMessage
    required property bool rich
    required property string glyph
    required property var buttons
    required property int defaultIndex
    required property string checkText

    flags: Qt.Dialog
    modality: Qt.ApplicationModal
    color: Look.t.pane_surface
    width: Math.max(460, header.minimumWidth + 40, buttonRow.implicitWidth + 40)
    height: content.implicitHeight + 40
    minimumWidth: 360
    minimumHeight: content.implicitHeight + 40
    onClosing: root.vm.dismiss()

    FocusScope {
        anchors.fill: parent
        focus: true
        Keys.onEscapePressed: root.vm.dismiss()

        ColumnLayout {
            id: content
            anchors.fill: parent
            anchors.margins: 20
            spacing: 16

            DialogHeader {
                id: header
                title: root.title
                glyph: root.glyph
                Layout.fillWidth: true
                onCloseRequested: root.vm.dismiss()
            }
            BodyText {
                objectName: "messageText"
                text: root.message
                textFormat: root.rich ? Text.RichText : Text.PlainText
                onLinkActivated: link => Qt.openUrlExternally(link)
                Accessible.role: Accessible.StaticText
                Accessible.name: root.spokenMessage
            }
            SwitchButton {
                objectName: "messageCheck"
                visible: root.checkText !== ""
                text: root.checkText
                on: root.vm.checked
                onRequested: root.vm.setChecked(!root.vm.checked)
                Accessible.name: text
            }
            RowLayout {
                id: buttonRow
                spacing: 8
                Layout.fillWidth: true

                Item {
                    Layout.fillWidth: true
                }
                Repeater {
                    model: root.buttons
                    PushButton {
                        required property string modelData
                        required property int index
                        objectName: "messageButton" + index
                        text: modelData
                        look: index === root.defaultIndex ? "primary" : "plain"
                        focus: index === root.defaultIndex
                        onClicked: root.vm.answer(index)
                    }
                }
            }
        }
    }
}
