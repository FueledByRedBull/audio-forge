// The head of an OS-framed dialog scene: its glyph, its title, and where it is.
// OS-framed dialogs already provide a native titlebar close button, Esc, and bottom Cancel/Close,
// so no duplicate client-area close chrome is painted here.
pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts

RowLayout {
    id: header
    property string title
    property string subtitle
    // A code point of the system icon font; the tile is left out without that font.
    property string glyph
    // False when another item already reads the subtitle, such as a progress bar or a step strip.
    property bool subtitleAnnounced: true
    property string subtitleName: "dialogSubtitle"
    // A subtitle that is a whole instruction wraps instead of being cut off at the edge.
    property bool subtitleWraps: false
    spacing: 12
    // The narrowest the header can be without cutting off its title: the tile and the title.
    readonly property int minimumWidth: {
        titleMetrics.font
        return 30 + Math.ceil(titleMetrics.advanceWidth(header.title)) + 2 + spacing
    }

    FontMetrics {
        id: titleMetrics
        font.pixelSize: Look.fsTitle
        font.weight: Font.DemiBold
        font.family: Look.displayFamily
        font.letterSpacing: Look.tracking(Look.fsTitle)
    }

    Rectangle {
        visible: Look.hasIcons && header.glyph !== ""
        implicitWidth: 30
        implicitHeight: 30
        radius: Look.t.radiusControl
        color: Look.t.accent_fill
        border.color: Look.t.accent_edge
        Text {
            anchors.centerIn: parent
            text: header.glyph
            textFormat: Text.PlainText
            font.family: Look.t.iconFont
            font.pixelSize: Look.fsLead
            color: Look.t.accent_bright
            Accessible.ignored: true
        }
    }
    ColumnLayout {
        spacing: 2
        Layout.fillWidth: true
        Heading {
            objectName: "dialogTitle"
            text: header.title
            elide: Text.ElideRight
            Layout.fillWidth: true
            Accessible.role: Accessible.Heading
            Accessible.name: text
        }
        MutedText {
            objectName: header.subtitleName
            text: header.subtitle
            visible: text !== ""
            wrapMode: header.subtitleWraps ? Text.Wrap : Text.NoWrap
            elide: header.subtitleWraps ? Text.ElideNone : Text.ElideRight
            Layout.fillWidth: true
            Accessible.ignored: !header.subtitleAnnounced
            Accessible.role: Accessible.StaticText
            Accessible.name: text
        }
    }
}
