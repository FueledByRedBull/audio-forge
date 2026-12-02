// A caption that screen readers read, for text that carries a state (not a label of a control).
import QtQuick

Caption {
    Accessible.role: Accessible.StaticText
    Accessible.name: text
}
