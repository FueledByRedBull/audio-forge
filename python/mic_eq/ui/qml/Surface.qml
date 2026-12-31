// A card: children are laid out in a column inside a bordered, shadowed surface.
import QtQuick
import QtQuick.Effects
import QtQuick.Layouts

Item {
    id: surface
    default property alias content: body.data
    property int pad: 18
    property alias spacing: body.spacing
    // Software rendering draws no shadow effect.
    readonly property bool shadows: GraphicsInfo.api !== GraphicsInfo.Software
    implicitHeight: body.implicitHeight + 2 * pad
    Rectangle {
        anchors.fill: parent
        radius: Look.t.radiusCard
        border.color: Look.t.card_edge
        gradient: Gradient {
            GradientStop { position: 0; color: Look.t.card_top }
            GradientStop { position: 1; color: Look.t.card_surface }
        }
        // Optical specular catchlight across the top edge.
        Rectangle {
            x: parent.radius
            y: 1
            width: parent.width - 2 * parent.radius
            height: 1
            visible: !Look.t.highContrast
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0.0; color: "transparent" }
                GradientStop { position: 0.15; color: Qt.alpha(Look.t.card_highlight, 0.22) }
                GradientStop { position: 0.5; color: Qt.alpha(Look.t.card_highlight, 0.38) }
                GradientStop { position: 0.85; color: Qt.alpha(Look.t.card_highlight, 0.22) }
                GradientStop { position: 1.0; color: "transparent" }
            }
        }
        // Machined bottom inner edge shadow.
        Rectangle {
            x: parent.radius
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 1
            width: parent.width - 2 * parent.radius
            height: 1
            visible: !Look.t.highContrast
            color: Qt.alpha(Look.t.window_ground, 0.20)
        }
        layer.enabled: surface.shadows && surface.visible
        layer.effect: MultiEffect {
            shadowEnabled: true
            shadowColor: "black"
            shadowOpacity: 0.48
            shadowBlur: 0.9
            shadowVerticalOffset: 6
        }
    }
    ColumnLayout {
        id: body
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: surface.pad
        spacing: 14
    }
}
