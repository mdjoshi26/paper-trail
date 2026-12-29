from app.config import get_settings
from app.data_tool import DataService


if __name__ == "__main__":
    service = DataService(get_settings())
    service.initialize(reset=True)
    _, rows = service.execute_readonly("SELECT COUNT(*) FROM papers")
    print(f"Initialized {service.settings.sqlite_path} with {rows[0][0]} papers")
