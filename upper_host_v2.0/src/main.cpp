#include "MainWindow.h"
#include "PointCloudTypes.h"

#include <QApplication>
#include <QMetaType>
#include <QSurfaceFormat>

int main(int argc, char* argv[]) {
    QSurfaceFormat format;
    format.setRenderableType(QSurfaceFormat::OpenGL);
    format.setVersion(3, 3);
    format.setProfile(QSurfaceFormat::CoreProfile);
    format.setDepthBufferSize(24);
    format.setSamples(0);
    QSurfaceFormat::setDefaultFormat(format);

    QApplication app(argc, argv);
    QApplication::setApplicationName("OrbbecUpperHost");
    QApplication::setOrganizationName("OrbbecRouteA");
    qRegisterMetaType<PointCloud>("PointCloud");

    MainWindow window;
    window.show();

    return app.exec();
}
