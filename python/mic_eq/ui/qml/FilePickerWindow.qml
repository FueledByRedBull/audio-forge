// A file picker to open or save one file. The system picker is used where the platform has
// one, and this window stays hidden; where it has none, Qt's own picker opens inside this
// window (dialogs.py decides which and shows it). The answer goes back through `vm`.
import QtQuick
import QtQuick.Dialogs

Window {
    id: root

    required property var vm
    required property bool saving
    required property url folder
    required property url proposedFile
    required property var filters

    flags: Qt.Dialog
    modality: Qt.ApplicationModal
    color: Look.t.pane_surface
    width: 760
    height: 520
    minimumWidth: 480
    minimumHeight: 360
    onClosing: picker.reject()

    FileDialog {
        id: picker
        objectName: "filePicker"
        title: root.title
        fileMode: root.saving ? FileDialog.SaveFile : FileDialog.OpenFile
        currentFolder: root.folder
        selectedFile: root.proposedFile
        nameFilters: root.filters
        modality: Qt.ApplicationModal
        onAccepted: root.vm.submit(selectedFile.toString())
        onRejected: root.vm.dismiss()
    }
}
