// A one-line text prompt: a label, the field and OK and Cancel. The dialog service
// (dialogs.py) passes the label and starting text in and hears the answer through `vm`.
// Enter in the field is OK; Esc and closing the window cancel.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

Window {
    id: root

    required property var vm
    required property string label
    required property string startText

    flags: Qt.Dialog
    modality: Qt.ApplicationModal
    color: Look.t.pane_surface
    width: Math.max(420, header.minimumWidth + 40)
    height: content.implicitHeight + 40
    minimumWidth: 360
    minimumHeight: content.implicitHeight + 40
    onClosing: root.vm.dismiss()

    function submit() {
        root.vm.submit(field.text)
    }

    FocusScope {
        anchors.fill: parent
        focus: true
        Keys.onEscapePressed: root.vm.dismiss()

        ColumnLayout {
            id: content
            anchors.fill: parent
            anchors.margins: 20
            spacing: 12

            DialogHeader {
                id: header
                title: root.title
                Layout.fillWidth: true
                onCloseRequested: root.vm.dismiss()
            }
            BodyText {
                text: root.label
                Accessible.ignored: true
            }
            TextField {
                id: field
                objectName: "promptField"
                text: root.startText
                focus: true
                implicitHeight: 36
                leftPadding: 10
                rightPadding: 10
                color: Look.t.text_primary
                selectionColor: Look.t.accent
                selectedTextColor: Look.t.text_on_accent
                font.pixelSize: Look.fsBody
                Layout.fillWidth: true
                Accessible.name: root.label
                Component.onCompleted: selectAll()
                Keys.onReturnPressed: event => { if (!event.isAutoRepeat) root.submit() }
                Keys.onEnterPressed: event => { if (!event.isAutoRepeat) root.submit() }
                background: Rectangle {
                    radius: Look.t.radiusControl
                    color: Look.t.control_surface
                    border.color: Look.t.control_edge
                    FocusRing {
                        visible: field.activeFocus
                    }
                }
            }
            RowLayout {
                spacing: 8
                Layout.fillWidth: true

                Item {
                    Layout.fillWidth: true
                }
                PushButton {
                    objectName: "promptOk"
                    text: "OK"
                    look: "primary"
                    onClicked: root.submit()
                }
                PushButton {
                    objectName: "promptCancel"
                    text: "Cancel"
                    onClicked: root.vm.dismiss()
                }
            }
        }
    }
}
