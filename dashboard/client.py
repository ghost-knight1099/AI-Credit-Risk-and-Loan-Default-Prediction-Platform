import httpx


class APIError(Exception):
    pass


class RiskAPI:
    def __init__(self, url, transport=None):
        self.url = url.rstrip("/")
        self.transport = transport

    def request(self, method, path, payload=None):
        try:
            with httpx.Client(timeout=30, transport=self.transport) as client:
                response = client.request(method, f"{self.url}{path}", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 422:
                raise APIError("Check the form values and repayment status codes.") from error
            raise APIError(f"The risk service returned HTTP {status}.") from error
        except (httpx.RequestError, ValueError) as error:
            raise APIError(
                "The risk service could not be reached or returned an unreadable response."
            ) from error
