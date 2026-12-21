"""The legacy CPU simulation viewer has been removed."""

def main():
    raise SystemExit("CPU viewer removed. Use ./manage.sh eval --backend mujoco_warp for headless GPU evaluation.")

if __name__ == '__main__':
    main()
