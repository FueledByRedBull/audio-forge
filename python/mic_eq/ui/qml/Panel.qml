// A raised, rounded panel on the window ground: the sidebar and the main pane.
import QtQuick

Rectangle {
    id: panel
    property color topColor: Look.t.sidebar_top
    property color bottomColor: Look.t.sidebar_bottom
    radius: Look.t.radiusPanel
    border.color: Look.t.panel_edge
    gradient: Gradient {
        GradientStop { position: 0; color: panel.topColor }
        GradientStop { position: 1; color: panel.bottomColor }
    }
    // The light catching the top edge.
    Rectangle {
        x: panel.radius
        y: 1
        width: parent.width - 2 * panel.radius
        height: 1
        color: Look.t.panel_highlight
    }
}
