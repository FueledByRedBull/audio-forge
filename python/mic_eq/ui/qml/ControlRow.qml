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
            text: textRow, meter: meterBar, gateMeter: gateMeterBar
        })[line.row.kind]
    }
    Component {
        id: fieldRow
        RowLayout {
            spacing: 12
            opacity: line.p.enabled || Look.t.highContrast ? 1 : 0.45
            Fader {
                proxy: line.p
                // Each control carries its own drag step; the box beside it stays freely typable.
                snap: line.p && line.p.step > 0 ? line.p.step : 0
                Layout.fillWidth: true
            }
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
            implicitHeight: line.row.height ?? 18
            Accessible.role: Accessible.ProgressBar
            Accessible.name: line.row.label
            Accessible.description: line.p.valueText
        }
    }
    // The gate's level with its threshold line, and whether it is open, in words. Dragging
    // along the bar moves the threshold, through the same setting the slider below writes.
    Component {
        id: gateMeterBar
        ColumnLayout {
            spacing: 4
            QuickMeterItem {
                id: gateBar
                source: line.p
                implicitHeight: 18
                Layout.fillWidth: true
                Accessible.role: Accessible.ProgressBar
                Accessible.name: line.p.name
                Accessible.description: line.p.accessibleText
                MouseArea {
                    id: gateGrab
                    objectName: "gateThresholdGrab"
                    readonly property var threshold: line.row.threshold
                    // How far the threshold line is along the bar, in pixels.
                    readonly property real markerX: width * Math.max(0, Math.min(1,
                        (threshold.value - line.p.minimumDb) / (line.p.maximumDb - line.p.minimumDb)))
                    // Where the pointer took hold of the line, from the line; 0 for a press that jumped.
                    property real grabOffset: 0
                    function follow(x: real) {
                        const share = Math.max(0, Math.min(1, x / width))
                        const raw = line.p.minimumDb + share * (line.p.maximumDb - line.p.minimumDb)
                        const step = threshold.step
                        const snapped = step > 0 ? Math.round(raw / step) * step : raw
                        threshold.setValue(Math.max(threshold.minimum, Math.min(threshold.maximum, snapped)))
                    }
                    anchors.fill: parent
                    enabled: threshold.enabled
                    cursorShape: enabled ? Qt.SizeHorCursor : Qt.ArrowCursor
                    // A press on the line takes hold of it where it is; a press elsewhere puts it there.
                    onPressed: mouse => {
                        const offset = mouse.x - markerX
                        grabOffset = Math.abs(offset) <= 10 ? offset : 0
                        if (grabOffset === 0 && offset !== 0) follow(mouse.x)
                    }
                    onPositionChanged: mouse => { if (pressed) follow(mouse.x - grabOffset) }
                    onReleased: threshold.released()
                    onCanceled: threshold.released()
                }
                // The line, lit while it is held.
                Rectangle {
                    objectName: "gateThresholdHandle"
                    visible: gateGrab.enabled && gateGrab.pressed
                    x: gateGrab.markerX - width / 2
                    width: 4
                    height: parent.height
                    radius: 2
                    color: Look.t.accent
                    Accessible.ignored: true
                }
            }
            Text {
                textFormat: Text.PlainText
                text: line.p.valueText
                color: line.p.enabled ? Look.t.text_primary : Look.t.text_muted
                font.pixelSize: Look.fsBody
                elide: Text.ElideRight
                Layout.fillWidth: true
                // The bar's description says it already.
                Accessible.ignored: true
            }
        }
    }
}
