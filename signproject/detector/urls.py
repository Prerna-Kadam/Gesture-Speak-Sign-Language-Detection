from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('detect/', views.detect, name='detect'),
    path('video_feed/', views.video_feed, name='video_feed'),
    path('predict/', views.predict),
    path('get_prediction/', views.get_prediction, name='get_prediction'),

    # Authentication
    path('register/', views.register, name='register'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
]
