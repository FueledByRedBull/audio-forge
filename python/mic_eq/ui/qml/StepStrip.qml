// Shared step progress strip for wizard dialogs: one visual grammar (StepMark + name + state word)
// across Voice Setup, Auto-EQ Calibration, and Guided Setup. Supports a wrapping horizontal strip
// (default) or a vertical rail (`vertical: true`).
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts

Item {
    id: strip
    // List of `{ name: string, state: "done"|"now"|"skipped"|"next", word: string }`.
    required property var steps
    property bool vertical: false
    property string itemPrefix: "step"
    property string statePrefix: "stepState"
    // When true, each step announces its own name and state (used by vertical rails); when false,
    // the strip itself carries the summary Accessible.name set by the caller.
    property bool announceItems: false

    implicitWidth: vertical ? rail.implicitWidth : flow.implicitWidth
    implicitHeight: vertical ? rail.implicitHeight : flow.implicitHeight

    function markShape(state) {
        if (state === "done" || state === "completed")
            return "check"
        if (state === "now" || state === "current")
            return "dot"
        if (state === "skipped")
            return "dash"
        return "ring"
    }

    function markColor(state) {
        if (state === "done" || state === "completed")
            return Look.t.status_ok_dot
        if (state === "now" || state === "current")
            return Look.t.accent
        return Look.t.text_muted
    }

    function isActive(state) {
        return state === "now" || state === "current"
    }

    function isMuted(state) {
        return state === "next" || state === "pending" || state === "skipped"
    }

    Flow {
        id: flow
        visible: !strip.vertical
        width: parent.width
        spacing: 16
        Repeater {
            model: strip.vertical ? [] : strip.steps
            delegate: Row {
                id: hStep
                required property int index
                required property var modelData
                readonly property string st: modelData.state
                objectName: strip.itemPrefix + index
                spacing: 8
                Accessible.role: strip.announceItems ? Accessible.StaticText : Accessible.NoRole
                Accessible.name: strip.announceItems ? modelData.name + ": " + modelData.word : ""
                StepMark {
                    shape: strip.markShape(hStep.st)
                    color: strip.markColor(hStep.st)
                    anchors.verticalCenter: parent.verticalCenter
                }
                Column {
                    spacing: 0
                    Text {
                        text: hStep.modelData.name
                        textFormat: Text.PlainText
                        color: strip.isMuted(hStep.st) ? Look.t.text_muted : Look.t.text_primary
                        font.pixelSize: Look.fsBody
                        font.weight: strip.isActive(hStep.st) ? Font.DemiBold : Font.Normal
                        Accessible.ignored: true
                    }
                    MutedText {
                        objectName: strip.statePrefix + hStep.index
                        text: hStep.modelData.word
                        font.pixelSize: Look.fsCaption
                        Accessible.ignored: true
                    }
                }
            }
        }
    }

    ColumnLayout {
        id: rail
        visible: strip.vertical
        width: parent.width
        spacing: 8
        Repeater {
            model: strip.vertical ? strip.steps : []
            delegate: RowLayout {
                id: vStep
                required property int index
                required property var modelData
                readonly property string st: modelData.state
                objectName: strip.itemPrefix + index
                spacing: 10
                Layout.fillWidth: true
                Accessible.role: Accessible.StaticText
                Accessible.name: modelData.name + ": " + modelData.word
                StepMark {
                    shape: strip.markShape(vStep.st)
                    color: strip.markColor(vStep.st)
                }
                Text {
                    text: vStep.modelData.name
                    textFormat: Text.PlainText
                    color: strip.isActive(vStep.st) ? Look.t.text_primary : Look.t.text_muted
                    font.pixelSize: Look.fsBody
                    font.weight: strip.isActive(vStep.st) ? Font.DemiBold : Font.Normal
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                    Accessible.ignored: true
                }
                MutedText {
                    objectName: strip.statePrefix + vStep.index
                    text: vStep.modelData.word
                    font.pixelSize: Look.fsCaption
                    Accessible.ignored: true
                }
            }
        }
    }
}
