// Health page: what the stream is doing, in words, with the engine's counters behind a section.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import AudioForge

Page {
    id: healthPage
    objectName: "healthPage"
    // The shared model, and the bridge for the diagnostics export and the drop counter.
    required property var m
    required property QuickBridge ui
    Heading {
        objectName: "healthTitle"
        text: "Health"
        Layout.topMargin: 4
        Layout.leftMargin: 2
        Accessible.role: Accessible.Heading
        Accessible.name: text
    }
    Surface {
        Layout.fillWidth: true
        Heading {
            text: healthPage.m.health.advice.text
            font.pixelSize: Look.fsHeading
            font.weight: Font.Normal
            wrapMode: Text.Wrap
            Layout.fillWidth: true
            Accessible.name: healthPage.m.health.advice.name + ": " + text
        }
        Caption {
            text: healthPage.m.health.route.text
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }
    }
    Repeater {
        model: [["Signal", healthPage.m.health.signal], ["Stream", healthPage.m.health.stream]]
        delegate: Surface {
            id: group
            required property var modelData
            spacing: 10
            Layout.fillWidth: true
            Title { text: group.modelData[0] }
            Repeater {
                model: group.modelData[1]
                delegate: HealthRow {
                    required property var modelData
                    row: modelData
                    Layout.fillWidth: true
                }
            }
        }
    }
    Surface {
        Layout.fillWidth: true
        Disclosure {
            id: details
            m: healthPage.m
            text: "Technical details"
            subject: "health"
            Layout.fillWidth: true
        }
        Caption {
            visible: details.open
            text: "Point at or Tab to Drops or Recovery for the engine's raw counters, which a support report can include."
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }
        RowLayout {
            visible: details.open
            spacing: 12
            onVisibleChanged: if (visible) fadeIn.restart()
            FadeIn on opacity { id: fadeIn }
            Btn {
                text: "Export diagnostics"
                help: "Save a support snapshot without audio or device names (Ctrl+Shift+D)"
                enabled: true
                onClicked: healthPage.ui.exportDiagnostics()
            }
            Btn {
                text: "Reset drop counter"
                help: "Set the dropped-audio count back to zero."
                enabled: true
                onClicked: healthPage.ui.resetDrops()
            }
            Item { Layout.fillWidth: true }
        }
    }
}
