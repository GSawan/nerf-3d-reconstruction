@echo off
echo Neo3D - Open Browser lab for WebGPU or Studio for the native CUDA pipeline.
echo Use StartNeo3D.cmd --browser to open the lab directly.
call "%~dp0Start-Neo3D.cmd" %*
exit /b %errorlevel%
