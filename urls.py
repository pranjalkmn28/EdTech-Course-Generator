from django.urls import path
from api.views import generate_view, health_view

urlpatterns = [
    path("generate", generate_view),
    path("health",   health_view),
]
