"""Worlds composed directly in MuJoCo: catalog models, structures, surfaces and light.

Every placed thing is an ordinary scene entity, so physics, training, selection and the
editor treat it like any other: catalog models and structures become mesh entities whose
convex shapes collide and whose PBR surfaces Filament draws; the scene's look (lights, an
HDRI sky, exposure and fog) only changes what renderers draw.
"""
