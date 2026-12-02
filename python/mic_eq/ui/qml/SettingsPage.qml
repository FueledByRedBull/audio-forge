// Settings page: the audio input choices, then a card of lines for each group of settings.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts

Page {
    id: settingsPage
    // The shared model.
    required property var m
    Surface {
        Layout.fillWidth: true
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
            spacing: 2
            Layout.fillWidth: true
            Title { text: menuCard.modelData.title; bottomPadding: 10 }
            Repeater {
                model: menuCard.modelData.rows
                delegate: SettingRow {
                    required property var modelData
                    m: settingsPage.m
                    row: modelData
                    Layout.fillWidth: true
                }
            }
        }
    }
}
