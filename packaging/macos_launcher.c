#include <limits.h>
#include <mach-o/dyld.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void fail(const char *message) {
    fprintf(stderr, "Workshop: %s\n", message);
    exit(EXIT_FAILURE);
}

static void join(char path[PATH_MAX], const char *parent, const char *child) {
    int written = snprintf(path, PATH_MAX, "%s/%s", parent, child);
    if (written < 0 || written >= PATH_MAX) {
        fail("path is too long");
    }
}

int main(int argc, char **argv) {
    char executable[PATH_MAX], directory[PATH_MAX], python[PATH_MAX];
    char backend[PATH_MAX], materials[PATH_MAX], data[PATH_MAX];
    uint32_t size = sizeof executable;
    if (_NSGetExecutablePath(executable, &size) != 0 || !realpath(executable, directory)) {
        fail("could not find the app bundle");
    }
    char *filename = strrchr(directory, '/');
    if (!filename) {
        fail("could not find the app bundle");
    }
    *filename = '\0';
    char *macos_folder = strrchr(directory, '/');
    if (!macos_folder) {
        fail("could not find the app bundle");
    }
    *macos_folder = '\0';

    join(python, directory, "Resources/python/bin/python3");
    join(backend, directory, "Resources/workshop/backend");
    join(materials, directory, "Resources/workshop/materials");
    if (!getenv("WORKSHOP_DATA")) {
        const char *home = getenv("HOME");
        if (!home || !*home) {
            fail("HOME is required to locate application data");
        }
        join(data, home, "Library/Application Support/Workshop");
        setenv("WORKSHOP_DATA", data, 1);
    }
    unsetenv("PYTHONHOME");
    unsetenv("PYTHONEXECUTABLE");
    unsetenv("__PYVENV_LAUNCHER__");
    unsetenv("WORKSHOP_RUNTIME_MANIFESTS");
    setenv("PYTHONPATH", backend, 1);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
    setenv("WORKSHOP_MATERIALS", materials, 0);
    setenv("WORKSHOP_DEVICE", "cpu", 0);
    setenv("MUJOCO_GL", "glfw", 0);

    char **command = calloc((size_t)argc + 3, sizeof *command);
    if (!command) {
        fail("could not allocate launcher arguments");
    }
    command[0] = python;
    command[1] = "-m";
    if (argc > 1 && !strcmp(argv[1], "--self-test")) {
        command[2] = "workshop.self_test";
        for (int i = 2; i < argc; ++i) {
            command[i + 1] = argv[i];
        }
    } else {
        command[2] = "workshop.desktop";
        for (int i = 1; i < argc; ++i) {
            command[i + 2] = argv[i];
        }
    }
    execv(python, command);
    perror("Workshop: could not start bundled Python");
    return EXIT_FAILURE;
}
