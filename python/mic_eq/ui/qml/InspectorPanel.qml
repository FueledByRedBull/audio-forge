// One stage in the inspector: its switch, its controls and readings, and what it is for.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import AudioForge

ColumnLayout {
    id: panel
    // The shared model and the bridge (for the level history).
    required property var m
    required property QuickBridge ui
    // A stage of `m.stages`, or the Input cleanup card.
    required property var modelData
    readonly property alias card: panel.modelData
    // The colour of the glass this lies on; the controls fade into it at the page's edges.
    property color surface: Look.t.app_surface
    // Where keyboard focus lands when the panel opens.
    readonly property Item first: card.toggle ? onSwitch : closeButton
    signal closeRequested(int reason)
    spacing: 0
    RowLayout {
        spacing: 10
        Layout.fillWidth: true
        Layout.margins: 18
        Layout.bottomMargin: 10
        Text {
            text: panel.card.name
            textFormat: Text.PlainText
            color: Look.t.text_primary
            font.pixelSize: Look.fsLead
            font.weight: Font.DemiBold
            elide: Text.ElideRight
            Layout.fillWidth: true
            Accessible.role: Accessible.Heading
            Accessible.name: text
        }
        // The key that does what the cross does.
        EscChip {}
        CloseCross {
            id: closeButton
            Accessible.name: "Close " + panel.card.name
            onClicked: panel.closeRequested(visualFocus ? Qt.TabFocusReason : Qt.MouseFocusReason)
        }
    }
    RowLayout {
        visible: !!panel.card.toggle
        spacing: 12
        Layout.fillWidth: true
        Layout.leftMargin: 18
        Layout.rightMargin: 18
        Layout.bottomMargin: 12
        // Said in words, so the state does not rest on the switch's colour.
        StatusText {
            text: panel.card.name + (panel.card.toggle && panel.card.toggle.checked ? " is on" : " is off")
            color: Look.t.text_primary
            Layout.fillWidth: true
        }
        Toggle { id: onSwitch; proxy: panel.card.toggle }
    }
    Rectangle {
        implicitHeight: 1
        color: Look.t.glass_edge
        Layout.fillWidth: true
    }
    Page {
        leftInset: 18
        rightInset: 12
        spacing: 14
        scrollName: panel.card.name + " scroll bar"
        edgeColor: panel.surface
        // The lines above and below already divide it from the header and the footer.
        edgeDividers: false
        Layout.fillWidth: true
        Layout.fillHeight: true
        Layout.topMargin: 10
        StatusChip {
            proxy: panel.card.alert
            visible: !!proxy && (proxy.state === "warn" || proxy.state === "bad")
            Layout.fillWidth: true
        }
        Repeater {
            // A row marked `lead` (a stage's live reading) shows above the controls.
            model: panel.card.rows.filter(row => !!row.lead).concat(panel.card.rows.filter(row => !row.lead))
            delegate: ControlRow {
                required property var modelData
                m: panel.m
                row: modelData
                Layout.fillWidth: true
            }
        }
        ColumnLayout {
            visible: panel.card.trace && panel.ui.levels.length > 1
            spacing: 6
            Layout.fillWidth: true
            LevelTrace {
                points: panel.ui.levels
                Layout.fillWidth: true
                implicitHeight: 52
                Accessible.role: Accessible.Graphic
                Accessible.name: "Input and output level history"
            }
            Row {
                spacing: 14
                Repeater {
                    model: [["Input", Look.t.text_muted, false], ["Output", Look.t.accent, true]]
                    delegate: Row {
                        id: key
                        required property var modelData
                        spacing: 6
                        // The swatch is the line as drawn: output is dashed (two 6 px dashes, 3 px apart).
                        Row {
                            spacing: 3
                            anchors.verticalCenter: parent.verticalCenter
                            Repeater {
                                model: key.modelData[2] ? 2 : 1
                                delegate: Rectangle {
                                    width: key.modelData[2] ? 6 : 15
                                    height: 2
                                    color: key.modelData[1]
                                }
                            }
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: parent.modelData[0]
                            color: Look.t.text_muted
                            font.pixelSize: Look.fsCaption
                        }
                    }
                }
            }
        }
        Disclosure {
            id: more
            m: panel.m
            text: "Advanced"
            subject: panel.card.name
            visible: panel.card.advanced.length > 0
            Layout.fillWidth: true
        }
        Repeater {
            model: more.open ? panel.card.advanced : []
            delegate: ControlRow {
                required property var modelData
                m: panel.m
                row: modelData
                Layout.fillWidth: true
                FadeIn on opacity {}
            }
        }
        StatusChip {
            proxy: panel.card.readout ?? null
            visible: !!proxy
            Layout.fillWidth: true
        }
        BodyText {
            text: panel.card.help
            visible: text !== ""
            color: Look.t.text_muted
            Layout.bottomMargin: 8
        }
    }
    Rectangle {
        implicitHeight: 1
        color: Look.t.glass_edge
        Layout.fillWidth: true
    }
    RowLayout {
        spacing: 8
        Layout.fillWidth: true
        Layout.margins: 12
        IconBtn { proxy: panel.m.presets.undo; glyph: panel.m.glyphs.undo; visible: Look.hasIcons }
        IconBtn { proxy: panel.m.presets.redo; glyph: panel.m.glyphs.redo; visible: Look.hasIcons }
        Btn { proxy: panel.m.presets.undo; visible: !Look.hasIcons }
        Btn { proxy: panel.m.presets.redo; visible: !Look.hasIcons }
        Item { Layout.fillWidth: true }
    }
}
