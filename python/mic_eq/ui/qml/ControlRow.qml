// One line of controls on a page or in the inspector: a caption and the control its `row` names.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import AudioForge

RowLayout {
    id: line
    // The shared model, for the controls that need it.
    required property var m
    property var row
    readonly property var p: row.proxy
    visible: p.shown
    spacing: 12
    Caption {
        text: line.row.label
        tip: line.p.toolTip
        focusable: false
        visible: text !== "" && line.row.kind !== "toggle"
        opacity: line.p.enabled || Look.t.highContrast ? 1 : 0.45
        color: !line.p.enabled && Look.t.highContrast ? Look.t.action_disabled_text : Look.t.text_muted
        Layout.preferredWidth: 108
    }
    Loader {
        Layout.fillWidth: true
        sourceComponent: ({
            field: fieldRow, number: numberRow, combo: comboRow, toggle: toggleRow,
            text: textRow, meter: meterBar
        })[line.row.kind]
    }
    Component {
        id: fieldRow
        RowLayout {
            spacing: 12
            opacity: line.p.enabled || Look.t.highContrast ? 1 : 0.45
            Fader { proxy: line.p; Layout.fillWidth: true }
            ValueBox { m: line.m; proxy: line.p; display: line.row.display }
        }
    }
    Component {
        id: numberRow
        RowLayout {
            opacity: line.p.enabled || Look.t.highContrast ? 1 : 0.45
            Item { Layout.fillWidth: true }
            ValueBox { m: line.m; proxy: line.p }
        }
    }
    Component { id: comboRow; Picker { m: line.m; proxy: line.p } }
    Component {
        id: toggleRow
        RowLayout {
            Toggle { proxy: line.p; text: line.row.label !== "" ? line.row.label : line.p.text }
            Item { Layout.fillWidth: true }
        }
    }
    Component {
        id: textRow
        Text {
            textFormat: Text.PlainText
            text: line.p.text
            color: line.row.label !== "" ? Look.t.text_primary : Look.t.text_muted
            font.pixelSize: Look.fsBody
            wrapMode: Text.Wrap
            horizontalAlignment: line.row.label !== "" ? Text.AlignRight : Text.AlignLeft
            Accessible.name: line.p.name !== "" ? line.p.name + ": " + text : text
        }
    }
    Component {
        id: meterBar
        QuickMeterItem {
            source: line.p
            implicitHeight: 18
            Accessible.role: Accessible.ProgressBar
            Accessible.name: line.row.label
            Accessible.description: line.p.valueText
        }
    }
}
