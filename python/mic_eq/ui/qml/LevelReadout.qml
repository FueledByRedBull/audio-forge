// A level meter in the toolbar: its name, a thin bar, and the reading when there is room.
import QtQuick
import QtQuick.Layouts
import AudioForge

RowLayout {
    id: readout
    property var meter
    property string label
    property bool valueShown: true
    // The widths of the three parts, fixed by the toolbar so the row does not shift.
    property real labelWidth: 0
    property real barWidth: 0
    property real valueWidth: 0
    spacing: 6
    // A clip is said by a word on a filled tag, as on the upright meter, not by colour alone.
    Rectangle {
        implicitWidth: readout.labelWidth
        implicitHeight: readoutLabel.implicitHeight + 2
        radius: 3
        color: readout.meter.clipTagShown ? Look.t.meter_clip : "transparent"
        Caption {
            id: readoutLabel
            anchors.centerIn: parent
            text: readout.meter.clipTagShown ? "CLIP" : readout.label
            color: readout.meter.clipTagShown ? Look.t.text_on_mark
                 : readout.label === "IN" ? Look.t.signal_in : Look.t.text_primary
            font.pixelSize: Look.fsCaption
            font.weight: Font.DemiBold
            Accessible.ignored: true
        }
    }
    QuickMeterItem {
        source: readout.meter
        horizontal: true
        segmented: true
        implicitHeight: 9
        Layout.preferredWidth: readout.barWidth
        Accessible.role: Accessible.ProgressBar
        Accessible.name: readout.meter.name
        // The reading first; it changes only when the whole-dB value or the words do.
        Accessible.description: readout.meter.accessibleText
    }
    Caption {
        visible: readout.valueShown
        text: readout.meter.valueText
        color: Look.t.text_primary
        font.pixelSize: Look.fsBody
        font.weight: Font.DemiBold
        font.features: { "tnum": 1 }
        Layout.preferredWidth: readout.valueWidth
        Accessible.ignored: true
    }
}
